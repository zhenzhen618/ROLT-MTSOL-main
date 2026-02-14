# src/models/__init__.py
# 目的：允许你删掉 iTransformer/ 并把实现迁移到 src/models/ 后，
#      不会因为缺少某个模型文件（例如 ROPT.py）而导致整个包无法导入。

__all__ = []

# 可选导出：如果你未来把 ROPT.py 放回 src/models/，这里会自动生效；
# 如果没有该文件，也不会报错影响其它模块（如 train_iTransformer）导入。
try:
    from .ROPT import ROPT  # noqa: F401
    __all__.append("ROPT")
except Exception:
    pass
