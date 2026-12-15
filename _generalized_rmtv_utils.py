"""Internal helpers of the similarity solver.

Import this module before scipy.integrate: it sets GFORTRAN_UNBUFFERED_PRECONNECTED, which
gfortran reads when its library is loaded. Import it also before numpy, whose OpenBLAS may load
the same gfortran library.
"""
import contextlib
import os
import sys

# gfortran buffers stdout when it is not a terminal, and would write the LSODA warnings after
# stdout_redirected restores stdout
os.environ.setdefault('GFORTRAN_UNBUFFERED_PRECONNECTED', 'y')

import numpy as np


@contextlib.contextmanager
def stdout_redirected(to=os.devnull):
    """Silence an ODE integration: redirect the file descriptor of stdout to the file to, by
    default os.devnull, and ignore the floating-point warnings of numpy.

    LSODA (Fortran) writes its warnings directly to the file descriptor, which redirecting
    sys.stdout does not catch.
    """
    sys.stdout.flush()
    stdout_fd = sys.stdout.fileno()
    saved_fd = os.dup(stdout_fd)
    try:
        # next to a sonic line the integrator tries steps on which the right-hand side overflows or
        # divides by ~0; such steps are rejected, or end in an event or a failure that is reported
        with open(to, 'wb') as target, np.errstate(all='ignore'):
            os.dup2(target.fileno(), stdout_fd)
            yield
    finally:
        sys.stdout.flush()
        os.dup2(saved_fd, stdout_fd)
        os.close(saved_fd)
