"""Real-gcc object compile of single kernel files, per architecture.

Ported from ``backops-linux`` ``shared/kernel_build``: :mod:`.arch` (cross
toolchains, per-compiler output directories), :mod:`.ccflags` (subsystem
``-I`` roots) and :mod:`.compile` (``make <file>.o`` with the pristine-tree
differential). Import the modules directly — ``linux_kernel_kbuild`` imports
:mod:`.arch` while the existence package is still initializing, so this
package must not import :mod:`.compile` eagerly.
"""
