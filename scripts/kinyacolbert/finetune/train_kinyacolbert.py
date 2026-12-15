#!/usr/bin/env python3
"""Run DeepKIN-AgAI's trainer (deepkin/train/flex_trainer.py) for KinyaColBERT without its speech dependencies.

flex_train_tools.py imports the authors' text-to-speech modules (librosa, torchaudio, scipy, tap) at the
top, although only the 'flex_tts' model type uses them. This launcher registers empty stand-ins for those
three modules and then calls the unchanged trainer, so nothing in the authors' code or in the evaluation
environment is modified. Arguments are passed through to flex_trainer.

The stand-ins are installed at import time (not under __main__), so the worker processes that
torch.multiprocessing.spawn starts get them too.
"""
import logging
import logging.config
import os
import random
import sys
import types


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m


def _unused(*_a, **_k):
    raise RuntimeError("Speech (TTS) components are not available in this launcher")


_stub("deepkin.models.flex_tts", FlexTTSTrainer=_unused)
_stub("deepkin.modules.tts_arguments", tts_base_args=_unused, TTSArguments=object)
_stub("deepkin.modules.tts_data", TextAudioSpeakerLoader=_unused, TextAudioSpeakerCollate=_unused,
      DistributedBucketSampler=_unused)

from deepkin.train.flex_trainer import trainer_main  # noqa: E402  (after the stand-ins)

if __name__ == "__main__":
    # Same start-up as flex_trainer.py's own __main__ block.
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = f"{random.randint(6060, 9595)}"
    os.environ["NUMEXPR_NUM_THREADS"] = "8"
    logging.basicConfig(level="WARNING", stream=sys.stdout)
    logging.config.dictConfig({"version": 1, "level": "WARNING", "disable_existing_loggers": True})
    trainer_main()