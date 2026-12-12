(.venv) DSN127macprof:aula3 sn1074897$ python3.12 main.py
/Users/sn1074897/Documents/flavio_ricardo/aula3/.venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py:14: UserWarning: A NumPy version >=2.0.0 and <2.8.0 is required for this version of SciPy (detected version 1.26.4)
  from scipy.sparse import csr_array, issparse
/Users/sn1074897/Documents/flavio_ricardo/aula3/.venv/lib/python3.12/site-packages/scipy/sparse/_sputils.py:17: FutureWarning: In the future `np.long` will be defined as the corresponding NumPy scalar.
  np.uintc, np.long, np.ulong, np.longlong, np.ulonglong,
Traceback (most recent call last):
  File "/Users/sn1074897/Documents/flavio_ricardo/aula3/main.py", line 11, in <module>
    from sklearn.model_selection import train_test_split
  File "/Users/sn1074897/Documents/flavio_ricardo/aula3/.venv/lib/python3.12/site-packages/sklearn/__init__.py", line 70, in <module>
    from sklearn.base import clone  # noqa: E402
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/sn1074897/Documents/flavio_ricardo/aula3/.venv/lib/python3.12/site-packages/sklearn/base.py", line 20, in <module>
    from sklearn.utils._metadata_requests import _MetadataRequester, _routing_enabled
  File "/Users/sn1074897/Documents/flavio_ricardo/aula3/.venv/lib/python3.12/site-packages/sklearn/utils/__init__.py", line 9, in <module>
    from sklearn.utils._chunking import gen_batches, gen_even_slices
  File "/Users/sn1074897/Documents/flavio_ricardo/aula3/.venv/lib/python3.12/site-packages/sklearn/utils/_chunking.py", line 11, in <module>
    from sklearn.utils._param_validation import Interval, validate_params
  File "/Users/sn1074897/Documents/flavio_ricardo/aula3/.venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py", line 14, in <module>
    from scipy.sparse import csr_array, issparse
  File "/Users/sn1074897/Documents/flavio_ricardo/aula3/.venv/lib/python3.12/site-packages/scipy/sparse/__init__.py", line 250, in <module>
    from ._base import *
  File "/Users/sn1074897/Documents/flavio_ricardo/aula3/.venv/lib/python3.12/site-packages/scipy/sparse/_base.py", line 8, in <module>
    from ._sputils import (asmatrix, check_shape,
  File "/Users/sn1074897/Documents/flavio_ricardo/aula3/.venv/lib/python3.12/site-packages/scipy/sparse/_sputils.py", line 17, in <module>
    np.uintc, np.long, np.ulong, np.longlong, np.ulonglong,
              ^^^^^^^
  File "/Users/sn1074897/Documents/flavio_ricardo/aula3/.venv/lib/python3.12/site-packages/numpy/__init__.py", line 333, in __getattr__
    raise AttributeError("module {!r} has no attribute "
AttributeError: module 'numpy' has no attribute 'long'. Did you mean: 'log'?