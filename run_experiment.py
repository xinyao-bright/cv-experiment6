"""Run a small-sample Inception-v3 transfer-learning experiment on Fashion-MNIST.

The same predeclared class-balanced split is used by three strategies. All
checkpoints are selected with validation cross entropy. Final test inference
begins only after training and validation selection have finished for all runs.
"""

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torchvision
from torchvision.datasets import FashionMNIST
from torchvision.models import Inception_V3_Weights

from model import LinearProbe, WEIGHT_URL, create_model, preprocess


ROOT = Path(__file__).resolve().parent
MODEL_NAMES = ("finetune", "frozen_pretrained", "frozen_random")
CLASS_NAMES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
               "Shirt", "Sneaker", "Bag", "Ankle boot")
HISTORY_FIELDS = ("model", "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds")


class RunLog:
    def __init__(self, path, resume):
        self.stream = path.open("a" if resume else "w", encoding="utf-8")

    def write(self, value):
        message = str(value)
        print(message, flush=True)
        self.stream.write(message + "\n")
        self.stream.flush()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue completed epochs for this exact configuration")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) <= 0:
        parser.error("epochs, batch size, and threads must be positive")
    if args.batch_size < 2:
        parser.error("Inception-v3 batch-normalization training requires batch size >=2")
    return args


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_history(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def stratified_indices(train_labels, test_labels, seed):
    generator = np.random.default_rng(seed)
    train, validation, test = [], [], []
    for digit in range(10):
        choices = np.flatnonzero(train_labels.numpy() == digit)
        generator.shuffle(choices)
        train.extend(choices[:60])
        validation.extend(choices[60:80])
        choices = np.flatnonzero(test_labels.numpy() == digit)
        generator.shuffle(choices)
        test.extend(choices[:100])
    # Sorted official indices make the test subset order simple to audit.
    return tuple(np.sort(np.asarray(x, dtype=np.int64)) for x in (train, validation, test))


def prepare_datasets(args, output, log):
    FashionMNIST.mirrors = ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"]
    source = FashionMNIST(args.data_dir, train=True, download=True)
    testing = FashionMNIST(args.data_dir, train=False, download=True)
    train, validation, test = stratified_indices(source.targets, testing.targets, args.seed)
    assert len(set(train) & set(validation)) == 0
    np.savez_compressed(output / "split_indices.npz", train=train, validation=validation, test=test,
                        train_labels=source.targets[train].numpy(),
                        validation_labels=source.targets[validation].numpy(),
                        test_labels=testing.targets[test].numpy())
    digest = hashlib.sha256(train.tobytes() + validation.tobytes() + test.tobytes()).hexdigest()
    split = {"train": len(train), "validation": len(validation), "test": len(test),
             "train_per_class": 60, "validation_per_class": 20, "test_per_class": 100,
             "sha256": digest, "hash_definition": "SHA256(train.int64.bytes + validation.int64.bytes + test.int64.bytes)",
             "training_source": "FashionMNIST official train", "test_source": "FashionMNIST official test"}
    log.write(f"Split ready train={len(train)} validation={len(validation)} test={len(test)} sha256={digest}")
    return source, testing, train, validation, test, split


def get_weight_path(data_dir, log):
    torch.hub.set_dir(str(data_dir / "torch_hub"))
    path = data_dir / "torch_hub" / "checkpoints" / WEIGHT_URL.rsplit("/", 1)[-1]
    if not path.exists():
        Inception_V3_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not digest.startswith("0cc3c7bd"):
        raise ValueError("The downloaded weights failed the official filename hash check")
    log.write(f"Official weight SHA256 {digest}")
    return path, digest


@torch.inference_mode()
def evaluate(model, images, labels, batch_size, device, is_features=False):
    model.eval()
    total_loss, parts = 0.0, []
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size].to(device)
        y = labels[start:start + batch_size].to(device)
        if not is_features:
            x = preprocess(x)
        logits = model(x)
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        parts.append(logits.cpu())
    logits = torch.cat(parts)
    probabilities = logits.double().softmax(dim=1).numpy()
    prediction = probabilities.argmax(axis=1)
    return {"accuracy": float(np.mean(prediction == labels.numpy())), "loss": total_loss / len(labels),
            "probabilities": probabilities, "prediction": prediction,
            "confidence": probabilities.max(axis=1)}


@torch.inference_mode()
def extract_features(model, images, batch_size, device, log, description):
    model.eval()
    model.fc = nn.Identity()
    model.dropout = nn.Identity()
    parts = []
    before = time.perf_counter()
    for start in range(0, len(images), batch_size):
        parts.append(model(preprocess(images[start:start + batch_size].to(device))).cpu())
        if start % (batch_size * 10) == 0:
            log.write(f"Feature cache {description}: {min(start + batch_size,len(images))}/{len(images)}")
    features = torch.cat(parts)
    log.write(f"Feature cache {description} finished in {time.perf_counter()-before:.2f}s")
    return features


def standardize(training, validation):
    mean = training.double().mean(dim=0)
    standard_deviation = training.double().std(dim=0, unbiased=False)
    scale = torch.where(standard_deviation > 0, standard_deviation, torch.ones_like(standard_deviation))
    return ((training.double()-mean)/scale).float(), ((validation.double()-mean)/scale).float(), mean, scale


def train(name, model, training, labels, validation, validation_labels, args, device,
          checkpoint_dir, cache_dir, history, log, config, all_parameter_count, feature_mode=False):
    learning_rate = 1e-4 if name == "finetune" else 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_loss, best_epoch, first_epoch, elapsed_before = float("inf"), None, 1, 0.0
    resume_path = cache_dir / f"{name}_resume.pt"
    if args.resume and resume_path.exists():
        saved = torch.load(resume_path, map_location=device, weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume configuration differs from the saved run")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        best_loss, best_epoch = saved["best_loss"], saved["best_epoch"]
        first_epoch = saved["epoch"] + 1
        elapsed_before = saved["train_seconds"]
        # Discard a partially committed history row if interruption happened
        # between writing histories.csv and the atomic resume checkpoint.
        history[:] = [row for row in history if row["model"] != name or row["epoch"] < first_epoch]
        save_history(args.output / "histories.csv", history)
        log.write(f"Resuming {name} at epoch {first_epoch}")
    before = time.perf_counter()
    for epoch in range(first_epoch, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        torch.manual_seed(args.seed + 1000 + epoch)
        order = torch.randperm(len(training), generator=torch.Generator().manual_seed(args.seed + epoch))
        correct, total_loss = 0, 0.0
        for start in range(0, len(training), args.batch_size):
            indices = order[start:start + args.batch_size]
            x, y = training[indices].to(device), labels[indices].to(device)
            if not feature_mode:
                x = preprocess(x)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
            correct += int((logits.argmax(dim=1) == y).sum())
        measured = evaluate(model, validation, validation_labels, args.batch_size, device, feature_mode)
        row = {"model": name, "epoch": epoch, "train_loss": total_loss / len(training),
               "train_accuracy": correct / len(training), "val_loss": measured["loss"],
               "val_accuracy": measured["accuracy"], "seconds": time.perf_counter()-epoch_start}
        history.append(row)
        save_history(args.output / "histories.csv", history)
        if measured["loss"] < best_loss:
            best_loss, best_epoch = measured["loss"], epoch
            atomic_save(checkpoint_dir / f"{name}.pt", {"model_state_dict": model.state_dict(),
                        "best_epoch": epoch, "validation_loss": best_loss, "config": config})
        seconds = elapsed_before + time.perf_counter()-before
        atomic_save(resume_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "best_loss": best_loss, "best_epoch": best_epoch, "epoch": epoch,
                    "train_seconds": seconds, "config": config})
        log.write(f"{name} epoch {epoch:02d}/{args.epochs} train_loss={row['train_loss']:.5f} "
                  f"train_acc={row['train_accuracy']:.5f} val_loss={row['val_loss']:.5f} "
                  f"val_acc={row['val_accuracy']:.5f} seconds={row['seconds']:.2f}")
    return {"best_epoch": best_epoch, "validation_loss": best_loss,
            "train_seconds": elapsed_before + time.perf_counter()-before,
            "parameter_count": all_parameter_count,
            "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "learning_rate": learning_rate, "dropout": 0.5, "batch_norm": "train" if name=="finetune" else "backbone eval",
            "feature_standardization": "none" if name=="finetune" else "training mean/std only"}


def metrics(evaluation, labels):
    cm = np.bincount(10*labels.numpy()+evaluation["prediction"],minlength=100).reshape(10,10)
    precision = np.divide(np.diag(cm),cm.sum(axis=0),out=np.zeros(10),where=cm.sum(axis=0)>0)
    recall = np.divide(np.diag(cm),cm.sum(axis=1),out=np.zeros(10),where=cm.sum(axis=1)>0)
    f1 = np.divide(2*precision*recall,precision+recall,out=np.zeros(10),where=(precision+recall)>0)
    return {"accuracy": evaluation["accuracy"], "loss": evaluation["loss"],
            "correct": int(np.trace(cm)), "total": int(cm.sum()), "macro_f1": float(f1.mean()),
            "confusion_matrix": cm.tolist(), "per_class": [
                {"label":i,"name":CLASS_NAMES[i],"precision":float(precision[i]),"recall":float(recall[i]),
                 "f1":float(f1[i]),"support":int(cm[i].sum())} for i in range(10)]}


def main():
    args = arguments()
    args.output.mkdir(parents=True,exist_ok=True)
    default_output = ROOT / "results"
    checkpoint_dir = args.checkpoint_dir or (ROOT / "checkpoints" if args.output.resolve()==default_output else args.output / "checkpoints")
    checkpoint_dir.mkdir(parents=True,exist_ok=True)
    cache_dir = args.data_dir / "experiment_cache"
    cache_dir.mkdir(parents=True,exist_ok=True)
    log = RunLog(args.output / "run.log",args.resume)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else "cpu" if args.device=="auto" else args.device)
    environment = {"python":platform.python_version(),"pytorch":torch.__version__,
                   "torchvision":torchvision.__version__,"numpy":np.__version__,"device":str(device),
                   "threads":args.threads,"platform":platform.platform()}
    log.write(json.dumps(environment,ensure_ascii=False))
    source, testing, train_indices, val_indices, test_indices, split = prepare_datasets(args,args.output,log)
    weight_path, weight_hash = get_weight_path(args.data_dir,log)
    config = {"epochs":args.epochs,"batch_size":args.batch_size,"seed":args.seed,"optimizer":"Adam",
              "finetune_learning_rate":1e-4,"probe_learning_rate":1e-3,"dropout":0.5,
              "input":"Tensor bilinear antialias resize299; gray replicated3; Normalize(.5,.5); transform_input=False",
              "aux_logits":False,"selection":"minimum validation cross entropy",
              "frozen_feature_transform":"training-only featurewise mean/std, population std; zero std replaced by1",
              "split_sha256":split["sha256"]}
    manifest = {"url":WEIGHT_URL,"sha256":weight_hash,"enum":"Inception_V3_Weights.IMAGENET1K_V1",
                "published_weights_include_aux":True,"experiment_aux_logits":False,"experiment_transform_input":False}
    atomic_json(args.output / "pretrained_manifest.json",manifest)
    atomic_json(args.output / "status.json",{"status":"running","config":config,"started_at":time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    training = source.data[train_indices,None].float()/255
    labels = source.targets[train_indices]
    validation = source.data[val_indices,None].float()/255
    validation_labels = source.targets[val_indices]
    history = []
    if args.resume and (args.output / "histories.csv").exists():
        for row in csv.DictReader((args.output / "histories.csv").open(encoding="utf-8")):
            history.append({key:row[key] if key=="model" else int(row[key]) if key=="epoch" else float(row[key]) for key in HISTORY_FIELDS})
    pretrained = create_model(True,weight_path,seed=args.seed)
    initial_head = copy.deepcopy(pretrained.fc.state_dict())
    total_parameters = sum(p.numel() for p in pretrained.parameters())
    assert total_parameters == 21806058
    summary = {"schema_version":1,"environment":environment,"config":config,"data_split":split,
               "classes":list(CLASS_NAMES),"pretrained":manifest,"models":{}}
    summary["models"]["finetune"] = train("finetune",pretrained.to(device),training,labels,validation,validation_labels,
                                              args,device,checkpoint_dir,cache_dir,history,log,config,total_parameters)
    del pretrained
    for name in MODEL_NAMES[1:]:
        cache_path = cache_dir / f"{name}_train_validation.pt"
        features = None
        if args.resume and cache_path.exists():
            saved = torch.load(cache_path,weights_only=True,map_location="cpu")
            if saved["config"]==config:
                features = saved
        if features is None:
            backbone = create_model(name=="frozen_pretrained",weight_path,seed=args.seed).to(device)
            for parameter in backbone.parameters():
                parameter.requires_grad_(False)
            before = time.perf_counter()
            train_features = extract_features(backbone,training,args.batch_size,device,log,name+" train")
            val_features = extract_features(backbone,validation,args.batch_size,device,log,name+" validation")
            train_features,val_features,mean,scale = standardize(train_features,val_features)
            features = {"train":train_features,"validation":val_features,"mean":mean,"scale":scale,
                        "feature_seconds":time.perf_counter()-before,"config":config}
            atomic_save(cache_path,features)
            del backbone
        head = LinearProbe(initial_head).to(device)
        result = train(name,head,features["train"],labels,features["validation"],validation_labels,args,device,
                       checkpoint_dir,cache_dir,history,log,config,total_parameters,feature_mode=True)
        result["feature_cache_seconds"] = features["feature_seconds"]
        result["zero_variance_features"] = int((features["scale"]==1).sum())
        saved = torch.load(checkpoint_dir / f"{name}.pt",weights_only=True,map_location="cpu")
        saved["feature_mean"],saved["feature_scale"] = features["mean"],features["scale"]
        atomic_save(checkpoint_dir / f"{name}.pt",saved)
        summary["models"][name] = result
        del head, features
    log.write("All training and validation selection finished. Beginning locked test evaluation.")
    test_images = testing.data[test_indices,None].float()/255
    test_labels = testing.targets[test_indices]
    arrays = {"test_images":testing.data[test_indices].numpy(),"test_labels":test_labels.numpy(),"test_indices":test_indices}
    evaluations = {}
    for name in MODEL_NAMES:
        selected = torch.load(checkpoint_dir / f"{name}.pt",weights_only=True,map_location="cpu")
        model = create_model(name!="frozen_random",weight_path,seed=args.seed).to(device)
        before = time.perf_counter()
        if name=="finetune":
            model.load_state_dict(selected["model_state_dict"])
            measured = evaluate(model,test_images,test_labels,args.batch_size,device)
        else:
            features = extract_features(model,test_images,args.batch_size,device,log,name+" test")
            features = ((features.double()-selected["feature_mean"])/selected["feature_scale"]).float()
            head = LinearProbe(initial_head).to(device)
            head.load_state_dict(selected["model_state_dict"])
            measured = evaluate(head,features,test_labels,args.batch_size,device,is_features=True)
            del features, head
        summary["models"][name]["test_seconds"] = time.perf_counter()-before
        summary["models"][name]["clean"] = metrics(measured,test_labels)
        wrong = np.flatnonzero(measured["prediction"]!=test_labels.numpy())
        wrong = wrong[np.argsort(-measured["confidence"][wrong],kind="stable")][:20]
        summary["models"][name]["top_errors"] = [
            {"index":int(i),"test_index":int(test_indices[i]),"true":int(test_labels[i]),
             "pred":int(measured["prediction"][i]),"confidence":float(measured["confidence"][i])} for i in wrong]
        evaluations[name] = measured
        arrays[f"{name}_probabilities"] = measured["probabilities"]
        log.write(f"TEST {name} accuracy={measured['accuracy']:.5f} loss={measured['loss']:.5f} "
                  f"macro_f1={summary['models'][name]['clean']['macro_f1']:.5f}")
        del model
    fields = ["test_index","true"]
    for name in MODEL_NAMES:
        fields.extend([f"{name}_pred",f"{name}_confidence"]+[f"{name}_p{i}" for i in range(10)])
    with (args.output / "predictions.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fields)
        writer.writeheader()
        for i in range(len(test_labels)):
            row={"test_index":int(test_indices[i]),"true":int(test_labels[i])}
            for name,measured in evaluations.items():
                row[f"{name}_pred"]=int(measured["prediction"][i])
                row[f"{name}_confidence"]=float(measured["confidence"][i])
                row.update({f"{name}_p{j}":float(measured["probabilities"][i,j]) for j in range(10)})
            writer.writerow(row)
    np.savez_compressed(args.output / "analysis.npz",**arrays)
    atomic_json(args.output / "summary.json",summary)
    atomic_json(args.output / "status.json",{"status":"complete","config":config,"finished_at":time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    log.write("Complete: summary.json, histories.csv, predictions.csv, analysis.npz, split_indices.npz and checkpoints saved.")
    log.stream.close()


if __name__=="__main__":
    main()
