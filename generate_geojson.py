#!/usr/bin/env python3
"""
generate_geojson.py — SAM2 Plant Dashboard
============================================
Converts COCO-format instances_default.json → plants.geojson

Coordinate system (Leaflet CRS.Simple compatible):
  Tile filename:  tile_COL_ROW.png
                  COL = x pixel offset from mosaic left (column, horizontal)
                  ROW = y pixel offset from mosaic top  (row, vertical, increases downward)

  GeoJSON coords: [lng, lat] = [col_px, -row_px]

  Negating the row value makes Leaflet CRS.Simple render tiles correctly
  right-side up (since Leaflet lat increases upward, pixel rows increase downward).

Usage:
  python generate_geojson.py

Output:
  plants.geojson  — FeatureCollection of bbox Polygons + rich metadata
"""

import json
import os
import re
import math
import logging
from collections import defaultdict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ─── Configuration ────────────────────────────────────────────────────────────

COCO_JSON   = "instances_default.json"
HEALTH_JSON = "instances_default_health.json"
OUTPUT_FILE = "plants.geojson"
TILES_JSON  = "tiles.json"     # all farm tiles (for full mosaic background)
IMAGES_DIR  = "images"         # folder containing tile_COL_ROW.png files
TILE_SIZE   = 640    # pixels per tile edge
MIN_AREA    = 10     # skip annotations smaller than this (noise filter)

# ─── Helpers ──────────────────────────────────────────────────────────────────

def parse_tile_offsets(filename: str):
    """
    Extract (col_offset, row_offset) from 'tile_COL_ROW.png'.

    col_offset  →  x-pixel of the tile's LEFT  edge in the full mosaic
    row_offset  →  y-pixel of the tile's TOP   edge in the full mosaic
                   (increases downward, as expected for image pixel coords)

    Returns (None, None) if filename doesn't match the pattern.
    """
    m = re.match(r"tile_(\d+)_(\d+)\.png$", filename)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def crown_class(area: float) -> str:
    """Classify plant crown by bounding-box area (px²)."""
    if area < 800:   return "small"
    if area < 2200:  return "medium"
    return "large"


def make_bbox_ring(gx: float, gy: float, bw: float, bh: float) -> list:
    """
    Build a closed GeoJSON polygon ring for a bounding box in Leaflet CRS.Simple space.

    Coordinate convention used throughout:
        GeoJSON point  [lng, lat] = [col_px,  -row_px]

    Ring vertices (visual order: top-left → top-right → bottom-right → bottom-left → close):
        TL: [gx,      -gy      ]   ← smallest row  → highest lat
        TR: [gx+bw,   -gy      ]
        BR: [gx+bw,   -(gy+bh) ]   ← largest  row  → lowest  lat
        BL: [gx,      -(gy+bh) ]
        TL: [gx,      -gy      ]   ← closed
    """
    return [
        [gx,       -gy       ],   # top-left
        [gx + bw,  -gy       ],   # top-right
        [gx + bw,  -(gy+bh)  ],   # bottom-right
        [gx,       -(gy+bh)  ],   # bottom-left
        [gx,       -gy       ],   # closed
    ]


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    # ── 1. Load primary COCO JSON ────────────────────────────────────────────
    if not os.path.exists(COCO_JSON):
        log.error(f"Primary COCO file not found: {COCO_JSON}")
        raise SystemExit(1)

    log.info(f"Loading {COCO_JSON} …")
    with open(COCO_JSON, encoding="utf-8") as f:
        coco = json.load(f)

    images_map  = {img["id"]: img for img in coco["images"]}
    cats_map    = {c["id"]: c["name"] for c in coco.get("categories", [])}
    annotations = coco["annotations"]

    log.info(f"  Images      : {len(images_map)}")
    log.info(f"  Annotations : {len(annotations)}")
    log.info(f"  Categories  : {cats_map}")

    # ── 2. Load optional health annotations ──────────────────────────────────
    health_map: dict = {}
    if os.path.exists(HEALTH_JSON):
        log.info(f"Loading {HEALTH_JSON} …")
        with open(HEALTH_JSON, encoding="utf-8") as f:
            h_coco = json.load(f)
        for ann in h_coco.get("annotations", []):
            health_map[ann["id"]] = ann
        log.info(f"  Health entries : {len(health_map)}")
    else:
        log.warning(f"{HEALTH_JSON} not found — health_score will be null for all plants")

    # ── 3. Process annotations ────────────────────────────────────────────────
    features  = []
    skipped   = defaultdict(int)
    size_dist = defaultdict(int)

    for ann in annotations:
        ann_id   = ann["id"]
        image_id = ann["image_id"]
        bbox     = ann.get("bbox", [])

        # ── Validate bbox ─────────────────────────────────────────────────────
        if len(bbox) != 4:
            log.debug(f"Ann {ann_id}: missing or malformed bbox — skip")
            skipped["no_bbox"] += 1
            continue

        bx, by, bw, bh = (float(v) for v in bbox)

        if bw <= 0 or bh <= 0:
            log.warning(f"Ann {ann_id}: degenerate bbox ({bw:.1f}×{bh:.1f}) — skip")
            skipped["bad_bbox"] += 1
            continue

        area = float(ann.get("area") or (bw * bh))
        if area < MIN_AREA:
            log.debug(f"Ann {ann_id}: area {area:.1f} < MIN_AREA={MIN_AREA} — skip (noise)")
            skipped["too_small"] += 1
            continue

        # ── Resolve tile offset from filename ────────────────────────────────
        img_info = images_map.get(image_id)
        if img_info is None:
            log.warning(f"Ann {ann_id}: image_id {image_id} not in images list — skip")
            skipped["no_image"] += 1
            continue

        tile_name = img_info["file_name"]
        col_offset, row_offset = parse_tile_offsets(tile_name)
        if col_offset is None:
            log.warning(f"Ann {ann_id}: cannot parse offsets from '{tile_name}' — skip")
            skipped["bad_tile"] += 1
            continue

        # ── Compute global pixel coordinates ─────────────────────────────────
        #
        #   tile_COL_ROW.png:
        #     COL  = tile's left  edge (x, increases →)
        #     ROW  = tile's top   edge (y, increases ↓)
        #
        #   Global position of annotation bbox:
        #     gx = COL + bx   (left  edge of bbox in mosaic)
        #     gy = ROW + by   (top   edge of bbox in mosaic)
        #
        gx = col_offset + bx
        gy = row_offset + by
        cx = gx + bw / 2      # centroid x
        cy = gy + bh / 2      # centroid y

        # ── Derived metrics ───────────────────────────────────────────────────
        diam  = 2.0 * math.sqrt(area / math.pi)  # assuming circular crown
        cls   = crown_class(area)
        cat   = cats_map.get(ann.get("category_id", 1), "plant")

        # ── Health score (best-effort join on annotation id) ──────────────────
        health = health_map.get(ann_id, {}).get("area")  # proxy for health score

        # ── Build GeoJSON polygon ring ────────────────────────────────────────
        #
        #   GeoJSON uses [longitude, latitude].
        #   With Leaflet CRS.Simple:  longitude = col_px,  latitude = -row_px
        #
        ring = make_bbox_ring(gx, gy, bw, bh)

        # ── Centroid in GeoJSON coords: [lng, lat] = [cx, -cy] ───────────────
        centroid_geojson = [cx, -cy]

        feature = {
            "type": "Feature",
            "properties": {
                # ── Identifiers ──────────────────────────
                "id":           ann_id,
                "plant_id":     f"#{ann_id}",
                "image_id":     image_id,
                "tile":         tile_name,
                "category":     cat,

                # ── Crown metrics ────────────────────────
                "crown_size":   round(area, 2),       # px²  (bbox area)
                "crown_diam":   round(diam, 2),        # px
                "crown_class":  cls,                   # "small" | "medium" | "large"

                # ── Global pixel position ────────────────
                #   raw pixel coordinates (useful for debugging / other tools)
                "col_offset":   col_offset,
                "row_offset":   row_offset,
                "centroid_x":   round(cx, 2),          # px from mosaic left
                "centroid_y":   round(cy, 2),          # px from mosaic top

                # ── Bounding box ─────────────────────────
                "bbox_x":       round(gx, 2),          # global left   edge
                "bbox_y":       round(gy, 2),          # global top    edge
                "bbox_w":       round(bw, 2),
                "bbox_h":       round(bh, 2),
                "bbox_local":   [round(v, 2) for v in [bx, by, bw, bh]],

                # ── Centroid in GeoJSON space ─────────────
                #   [lng, lat] = [col_px, -row_px]
                "centroid_geojson": [round(cx, 2), round(-cy, 2)],

                # ── Optional ─────────────────────────────
                "health_score": round(health, 2) if health is not None else None,
            },
            "geometry": {
                "type":        "Polygon",
                "coordinates": [ring],
            }
        }

        features.append(feature)
        size_dist[cls] += 1

    # ── 4. Write plants.geojson ───────────────────────────────────────────────
    geojson = {"type": "FeatureCollection", "features": features}

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(geojson, f, indent=2)

    # ── 5. Write tiles.json (all available tile images) ───────────────────────
    #
    # Scan the images/ folder to find EVERY tile_COL_ROW.png file.
    # This allows the frontend to display the full farm mosaic even for tiles
    # that have zero plant annotations.
    #
    tiles_list = []
    if os.path.isdir(IMAGES_DIR):
        for fname in sorted(os.listdir(IMAGES_DIR)):
            offsets = parse_tile_offsets(fname)
            if offsets[0] is None:
                continue
            col, row = offsets
            tiles_list.append({"name": fname, "col": col, "row": row})

        with open(TILES_JSON, "w", encoding="utf-8") as f:
            json.dump(tiles_list, f)

        log.info(f"  Written tiles.json      : {len(tiles_list)} tiles from '{IMAGES_DIR}/'")
    else:
        log.warning(f"  images/ folder not found — tiles.json not written.")

    # ── 5. Summary ────────────────────────────────────────────────────────────
    total_skipped = sum(skipped.values())

    log.info("═" * 60)
    log.info(f"  ✅ Written              : {OUTPUT_FILE}")
    log.info(f"  Total features          : {len(features)}")
    log.info(f"  Small  (< 800 px²)     : {size_dist['small']}")
    log.info(f"  Medium (800–2200 px²)  : {size_dist['medium']}")
    log.info(f"  Large  (> 2200 px²)    : {size_dist['large']}")
    log.info(f"  Total skipped           : {total_skipped}")
    if skipped:
        for reason, count in sorted(skipped.items()):
            log.info(f"    ↳ {reason:<20}: {count}")
    log.info("═" * 60)

    if len(features) == 0:
        log.warning("⚠️  No features written — check that instances_default.json has valid annotations.")
    else:
        log.info(f"  Coordinate system: GeoJSON [lng, lat] = [col_px, -row_px]")
        log.info(f"  Open index.html via:  python serve.py")


if __name__ == "__main__":
    main()