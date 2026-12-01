"""TrOCR (handwritten) recognition on top of EasyOCR's text detector.

TrOCR is a line/word recognizer with no detector of its own, so EasyOCR's CRAFT detector proposes
text boxes and TrOCR reads each crop. Confidence is the mean token probability of the output.
"""

from __future__ import annotations

import cv2
import numpy as np

from rxparse.ocr.base import OCREngine, OCRResult, OCRWord, group_into_lines

DEFAULT_MODEL = "microsoft/trocr-small-handwritten"


class TrOCREngine(OCREngine):
    name = "trocr"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        languages: list[str] | None = None,
        gpu: bool = False,
        batch_size: int = 16,
    ) -> None:
        import easyocr
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self._torch = torch
        self._detector = easyocr.Reader(
            languages or ["en"], gpu=gpu, recognizer=False, verbose=False
        )
        self.device = "cuda" if gpu and torch.cuda.is_available() else "cpu"
        self.processor = TrOCRProcessor.from_pretrained(model_id)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_id).to(self.device).eval()
        self.batch_size = batch_size

    def _boxes(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        horizontal, free = self._detector.detect(image)
        boxes = [(int(x0), int(y0), int(x1), int(y1)) for x0, x1, y0, y1 in horizontal[0]]
        for poly in free[0]:
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            boxes.append((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))))
        h, w = image.shape[:2]
        clipped = [(max(0, a), max(0, b), min(w, c), min(h, d)) for a, b, c, d in boxes]
        return [b for b in clipped if b[2] - b[0] >= 4 and b[3] - b[1] >= 4]

    def read(self, image: np.ndarray) -> OCRResult:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
        boxes = self._boxes(image)
        words: list[OCRWord] = []
        for i in range(0, len(boxes), self.batch_size):
            batch = boxes[i : i + self.batch_size]
            crops = [rgb[y0:y1, x0:x1] for x0, y0, x1, y1 in batch]
            texts, confs = self._recognize(crops)
            for box, text, conf in zip(batch, texts, confs, strict=True):
                if text.strip():
                    words.append(OCRWord(text.strip(), box, conf))
        return OCRResult(lines=group_into_lines(words))

    def _recognize(self, crops: list[np.ndarray]) -> tuple[list[str], list[float]]:
        torch = self._torch
        pixel_values = self.processor(images=crops, return_tensors="pt").pixel_values
        with torch.inference_mode():
            out = self.model.generate(
                pixel_values.to(self.device),
                max_new_tokens=48,
                num_beams=1,
                output_scores=True,
                return_dict_in_generate=True,
            )
            logprobs = self.model.compute_transition_scores(
                out.sequences, out.scores, normalize_logits=True
            )
        texts = self.processor.batch_decode(out.sequences, skip_special_tokens=True)
        pad = self.processor.tokenizer.pad_token_id
        generated = out.sequences[:, 1:]  # drop the decoder start token
        mask = (generated != pad).float()
        mean_logprob = (logprobs * mask).sum(1) / mask.sum(1).clamp(min=1)
        return texts, mean_logprob.exp().tolist()
