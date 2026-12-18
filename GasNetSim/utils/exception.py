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


class GasStateError(ValueError):
    """A gas state outside the equation of state's domain: pressure or
    temperature not finite or not positive. During an iteration this marks an
    iterate that left the physical region (e.g. a negative pressure); in a time
    series the step then counts as not converged."""
    pass
