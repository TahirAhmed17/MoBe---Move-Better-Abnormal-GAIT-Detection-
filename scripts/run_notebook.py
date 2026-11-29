import sys, time, nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError
path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=1800, kernel_name='python3', resources={'metadata': {'path': '.'}})
t = time.time()
try:
    client.execute()
    print(f'OK: executed all cells in {time.time()-t:.0f}s')
except CellExecutionError as e:
    print('FAILED:', str(e)[-3000:])
finally:
    nbformat.write(nb, path)
