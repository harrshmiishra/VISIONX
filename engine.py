import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

PROFILES = json.loads(Path("profiles.json").read_text())


@lru_cache(maxsize=1)
def detector():
    from ultralytics import YOLO

    path = Path(os.getenv("YOLO_WEIGHTS", "detector.pt"))
    if not path.is_file():
        raise RuntimeError("Defect checkpoint missing")
    return YOLO(path), "yolo11-" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]


@lru_cache(maxsize=1)
def anomaly_model():
    from anomalib.deploy import TorchInferencer

    path = Path(os.environ["PATCHCORE_WEIGHTS"])
    return TorchInferencer(path=path, device="cpu"), "patchcore-" + hashlib.sha256(
        path.read_bytes()
    ).hexdigest()[:12]


def decision(detections, profile, anomaly=False):
    penalties = profile["penalty"]
    score = max(0, 100 - sum(penalties[d["severity"]] for d in detections))
    if any(
        d["confidence"] >= profile["accept_conf"]
        and d["severity"] in profile["fail_levels"]
        for d in detections
    ):
        return "FAIL", score
    if (
        anomaly
        or any(d["confidence"] < profile["accept_conf"] for d in detections)
        or not profile["allow_auto_pass"]
    ):
        return "REVIEW", score
    return "PASS", score


def inspect(image, profile_name="commutator", use_anomaly=False):
    profile = PROFILES[profile_name]
    start = time.perf_counter()
    model, version = detector()
    pred = model.predict(image, imgsz=416, conf=profile["review_conf"], verbose=False)[
        0
    ]
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    detections = []
    for b in pred.boxes:
        coords = b.xyxy[0].tolist()
        x, y, u, v = coords
        label = pred.names[int(b.cls.item())]
        fraction = (u - x) * (v - y) / (image.width * image.height)
        severity = (
            "Critical"
            if fraction >= profile["critical_area"]
            else "Major"
            if fraction >= profile["major_area"]
            else profile["category_defaults"].get(label, "Minor")
        )
        confidence = float(b.conf.item())
        detections.append(
            dict(label=label, confidence=confidence, xyxy=coords, severity=severity)
        )
        draw.rectangle(coords, outline="#00ead7", width=3)
        draw.text(
            (x, max(0, y - 13)),
            f"{label} {confidence:.0%}",
            fill="#00ead7",
            stroke_width=1,
            stroke_fill="black",
        )
    heat, anomaly_score = None, None
    if use_anomaly:
        net, anomaly_version = anomaly_model()
        version += "/" + anomaly_version
        result = net.predict(image)
        anomaly_score = float(result.pred_score.item())
        arr = result.anomaly_map.detach().cpu().squeeze().numpy().clip(0, 1)
        import matplotlib

        heat = Image.fromarray(
            np.uint8(matplotlib.colormaps["inferno"](arr)[:, :, :3] * 255)
        ).resize(image.size)
        heat = Image.blend(image, heat, 0.6)
    status, score = decision(
        detections,
        profile,
        anomaly_score is not None and anomaly_score >= profile["anomaly_threshold"],
    )
    return (
        dict(
            status=status,
            quality_score=score,
            defects=detections,
            model_version=version,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            anomaly_score=anomaly_score,
            profile=profile_name,
            rule_version=hashlib.sha256(
                json.dumps(profile, sort_keys=True).encode()
            ).hexdigest()[:12],
        ),
        marked,
        heat,
    )
