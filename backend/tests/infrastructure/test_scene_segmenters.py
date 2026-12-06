from types import SimpleNamespace

import numpy as np
import pytest

from lsc_vision.domain.models import SegmentKind
from lsc_vision.domain.ports import SceneSegmenter
from lsc_vision.infrastructure.segmentation.yolo_scene import YoloSegSceneSegmenter


class StubYoloSeg:
    def __init__(self, masks: np.ndarray | None, conf: list[float]) -> None:
        self._result = SimpleNamespace(
            masks=None if masks is None else SimpleNamespace(data=masks),
            boxes=SimpleNamespace(conf=np.array(conf)),
        )
        self.options: dict = {}

    def predict(self, image, **options):
        self.options = options
        return [self._result]


def test_yolo_seg_returns_one_instance_per_person(image):
    masks = np.zeros((2, 120, 160))
    masks[0, :, :50] = 1
    masks[1, :, 100:] = 1
    model = StubYoloSeg(masks, [0.9, 0.6])
    segmenter = YoloSegSceneSegmenter(model)
    segments = segmenter.segment(image)

    assert isinstance(segmenter, SceneSegmenter)
    assert model.options["classes"] == [0]
    assert [s.instance_id for s in segments] == [1, 2]
    assert [s.score for s in segments] == pytest.approx([0.9, 0.6])
    assert all(s.label == "persona" and s.kind is SegmentKind.THING for s in segments)
    assert segments[1].mask.data[0, 120]


def test_yolo_seg_without_people_is_empty(image):
    assert YoloSegSceneSegmenter(StubYoloSeg(None, [])).segment(image) == []


def test_mask2former_separates_things_and_stuff(image):
    torch = pytest.importorskip("torch")
    from lsc_vision.infrastructure.segmentation.mask2former import Mask2FormerSceneSegmenter

    panoptic = torch.zeros((120, 160), dtype=torch.int32) + 1
    panoptic[:, 80:] = 2

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def __call__(self, images, return_tensors):
            return Inputs()

        def post_process_panoptic_segmentation(self, outputs, target_sizes):
            info = [
                {"id": 1, "label_id": 0, "score": 0.8},
                {"id": 2, "label_id": 100, "score": 0.7},
            ]
            return [{"segmentation": panoptic, "segments_info": info}]

    class Model(torch.nn.Module):
        config = SimpleNamespace(id2label={0: "person", 100: "wall"})

        def forward(self):
            return None

    segmenter = Mask2FormerSceneSegmenter(Processor(), Model(), device="cpu")
    person, wall = segmenter.segment(image)

    assert isinstance(segmenter, SceneSegmenter)
    assert (person.label, person.kind, person.instance_id) == ("persona", SegmentKind.THING, 1)
    assert (wall.label, wall.kind, wall.instance_id) == ("wall", SegmentKind.STUFF, None)
    assert person.mask.coverage == wall.mask.coverage == 0.5
