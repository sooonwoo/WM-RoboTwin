# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
from . import configs, distributed, modules

try:
    from .image2video import WanI2V
except ModuleNotFoundError:
    WanI2V = None

try:
    from .speech2video import WanS2V
except ModuleNotFoundError:
    WanS2V = None

from .text2video import WanT2V
from .textimage2video import WanTI2V

try:
    from .animate import WanAnimate
except ModuleNotFoundError:
    WanAnimate = None
