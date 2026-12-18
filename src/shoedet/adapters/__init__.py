"""Model adapters for shoedet.benchmark and shoedet.predict.

Each file is imported only when its model is asked for (see shoedet.models), so
their dependencies stay optional:

    local.py       RF-DETR, Grounding DINO, OWLv2, our shoe classifier  (extra: ml)
    yolo.py        Ultralytics YOLO, AGPL-3.0, benchmark only          (extra: yolo-bench)
    claude.py      Claude naming crops                                 (extra: frontier)
    openai_gpt.py  GPT naming crops                                    (extra: frontier)
    gemini.py      Gemini naming crops                                 (extra: frontier)
"""
