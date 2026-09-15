#  #!/usr/bin/env python
#  -*- coding: utf-8 -*-
#  ******************************************************************************
#    Copyright (c) 2022.
#    Developed by Yifei Lu
#    Last change on 3/15/22, 12:06 AM
#    Last change by yifei
#   *****************************************************************************
class InitializationError(Exception):
    pass


class FileNameError(Exception):
    pass


class ZeroFlowError(Exception):
    pass


class GasPropertyError(Exception):
    """A gas mixture cannot supply a property that a calculation needs.

    Deliberately has no fallback behind it: substituting a default (natural-gas
    heat capacities, an 0.8 kg/Sm3 standard density) yields a plausible-looking
    number that is off by ~7x for hydrogen, and off silently.
    """
    pass
