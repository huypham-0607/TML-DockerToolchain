# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /workspace
RUN pip install --only-binary=:all: \
    numpy==1.26.4 scipy==1.12.0 pandas==1.5.3 scikit-learn==1.1.3 \
    cvxpy==1.5.4 cylp==0.92.3 matplotlib==3.7.5 seaborn==0.11.2 \
    tqdm==4.67.1 notebook==7.3.3 ipykernel==6.29.5
COPY Adult/ ./Adult/
COPY compas/ ./compas/
COPY README.md LICENSE ./
# Migrate the copied Python 2 sources and notebooks, not the host checkout.
RUN python - <<'PY'
import re
from pathlib import Path
from lib2to3.refactor import RefactoringTool, get_fixers_from_package
import nbformat
from IPython.core.inputtransformer2 import TransformerManager

convert = RefactoringTool(get_fixers_from_package('lib2to3.fixes'))
for directory, module in [('Adult/code', 'DTools3'), ('compas/code', 'DTools2')]:
    root = Path(directory)
    script = root / (module + '.py')
    src = str(convert.refactor_string(script.read_text().expandtabs(4) + '\n', str(script)))
    src = src.replace('.as_matrix()', '.to_numpy()')
    src = re.sub(r'Variable\((self\.\w+\.shape\[\d\]),\s*(self\.\w+\.shape\[\d\])\)', r'Variable((\1, \2))', src)
    src = src.replace('sum_entries(', 'sum(').replace('mul_elemwise(', 'multiply(')
    src = src.replace('np.diag(PxydMarginal)*Pmap', 'np.diag(PxydMarginal) @ Pmap')
    src = src.replace('))*Pmap', ')) @ Pmap').replace('Pmap*self.dfMask_Pxy_to_Py.values', 'Pmap @ self.dfMask_Pxy_to_Py.values')
    src = src.replace('axis=0).T)', 'axis=0))')
    src = src.replace("pd.concat([self.dfP,dfMarginal],axis=1).fillna(0)['Frequency'].values", 'dfMarginal.reindex(self.dfP.index, fill_value=0).to_numpy()')
    compile(src, str(script), 'exec')
    script.write_text(src)

    for path in root.glob('*.ipynb'):
        nb = nbformat.read(path, as_version=4)
        nb.metadata.kernelspec = dict(name='python3', display_name='Python 3', language='python')
        nb.metadata.language_info = dict(name='python', version='3.11')
        for cell in nb.cells:
            if cell.cell_type != 'code':
                continue
            # Preserve IPython magic lines for interactive use.
            src = re.sub(r'(?m)^(\s*)([%!].*)$', r'\1# docker-ipython: \2', cell.source.expandtabs(4))
            src = str(convert.refactor_string(src + '\n', str(path)))
            src = src.replace('# docker-ipython: ', '')
            cell.source = src.replace('from DTools import', 'from ' + module + ' import').rstrip('\n')
            compile(TransformerManager().transform_cell(cell.source), str(path), 'exec')
        nbformat.write(nb, path)
PY
EXPOSE 8888
CMD ["bash"]
