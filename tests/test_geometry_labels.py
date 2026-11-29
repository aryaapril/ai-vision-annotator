import numpy as np

from app.ai.labels import build_label_map, in_vocab
from app.ai.segmenter import pick_mask
from app.geometry import (
    box_iou_matrix,
    box_iou_xywh,
    mask_iou,
    mask_to_polygons,
    polygon_area,
    polygons_bbox,
    polygons_to_mask,
)


def test_box_iou():
    assert box_iou_xywh([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert box_iou_xywh([0, 0, 10, 10], [20, 20, 5, 5]) == 0
    assert abs(box_iou_xywh([0, 0, 10, 10], [5, 0, 10, 10]) - 50 / 150) < 1e-9
    m = box_iou_matrix(np.array([[0, 0, 10, 10], [5, 0, 10, 10]]), np.array([[0, 0, 10, 10]]))
    assert m.shape == (2, 1) and abs(m[1, 0] - 1 / 3) < 1e-9
    assert box_iou_matrix(np.zeros((0, 4)), np.zeros((3, 4))).shape == (0, 3)


def test_mask_polygon_roundtrip():
    mask = np.zeros((100, 100), np.uint8)
    mask[20:60, 30:80] = 1
    rings = mask_to_polygons(mask, tolerance=1.0)
    assert len(rings) == 1 and len(rings[0]) == 4
    back = polygons_to_mask(rings, 100, 100)
    assert mask_iou(mask, back) > 0.95
    assert polygons_bbox(rings) == [30.0, 20.0, 49.0, 39.0]
    assert polygon_area([[0, 0], [10, 0], [10, 10], [0, 10]]) == 100


def test_mask_to_polygons_drops_specks_and_sorts():
    mask = np.zeros((100, 100), np.uint8)
    mask[10:20, 10:20] = 1  # 100 px
    mask[40:90, 40:90] = 1  # 2500 px
    mask[0:2, 98:100] = 1   # speck
    rings = mask_to_polygons(mask)
    assert len(rings) == 2
    assert polygon_area(rings[0]) > polygon_area(rings[1])


def test_label_mapping():
    vocab = ["person", "car", "traffic light", "dog"]  # stands in for a model's own names
    assert in_vocab("Persons", vocab) and in_vocab("cars", vocab) and in_vocab("Traffic_Light", vocab)
    assert not in_vocab("helmet", vocab) and not in_vocab("van", vocab)  # -> open-vocabulary detector
    m = build_label_map(vocab, {1: "Person", 2: "cars", 3: "helmet", 4: "van"})
    assert m == {"person": 1, "car": 2}


def test_pick_mask_prefers_whole_object():
    scores = np.array([0.95, 0.93, 0.70])
    areas = np.array([100, 900, 5000])
    assert pick_mask(scores, areas) == 1  # within margin and larger
    assert pick_mask(np.array([0.95, 0.80]), np.array([100, 900])) == 0  # outside margin


def test_arbitrate_hybrid_routing():
    from app.ai.detector import Detection as D
    from app.services.detection import arbitrate

    unknown = {"rhino", "buffalo"}
    rhino_box, zebra_box = [100, 100, 200, 150], [400, 50, 80, 60]
    closed = [D("elephant", rhino_box, 0.97), D("zebra", zebra_box, 0.6)]
    world = [D("rhino", [105, 98, 195, 150], 0.55), D("elephant", rhino_box, 0.20),
             D("zebra", zebra_box, 0.5), D("buffalo", [402, 52, 78, 58], 0.10)]
    kept_c, kept_w = arbitrate(closed, world, unknown)
    # the rhino is not an elephant: YOLO-World (which saw "rhino") overrules YOLO11
    assert [d.label for d in kept_c] == ["zebra"]
    # the zebra stays YOLO11's, and the weaker overlapping "buffalo" duplicate is dropped
    assert [w.label for w in kept_w] == ["rhino"]
    # no overlap with any YOLO-World box: YOLO11 is kept unchanged
    kc, kw = arbitrate([D("zebra", [0, 0, 10, 10], 0.9)], [], unknown)
    assert len(kc) == 1 and kw == []
