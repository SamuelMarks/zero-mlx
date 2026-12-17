#!/bin/bash
set -e
export UV_DYNAMIC_VERSIONING_BYPASS="2.2.0"
export PDM_BUILD_SCM_VERSION="2.2.0"
echo "Setting up local editable environment..."
if [ -d "../griffe/packages/griffelib" ]; then
  pip install -e ../griffe/packages/griffelib -e ../griffe/packages/griffecli -e ../griffe
  grep -vhE '^(#|-r |ml-ecosystem-snapshots|griffe @|$)' requirements.txt requirements-test.txt requirements-dev.txt | pip install -r /dev/stdin
else
  grep -vhE '^(#|-r |ml-ecosystem-snapshots|$)' requirements.txt requirements-test.txt requirements-dev.txt | pip install -r /dev/stdin
fi
grep -h '^ml-ecosystem-snapshots' requirements-test.txt | pip install --no-deps -r /dev/stdin
pip install --no-build-isolation --no-deps -e .
echo "Done!"
