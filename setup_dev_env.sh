#!/bin/bash
set -e
export UV_DYNAMIC_VERSIONING_BYPASS="2.2.0"
export PDM_BUILD_SCM_VERSION="2.2.0"
echo "Setting up local editable environment..."
if [ -d "../griffe/packages/griffelib" ]; then
  pip install -e ../griffe/packages/griffelib -e ../griffe/packages/griffecli -e ../griffe
fi
pip install -r requirements-dev.txt
pip install --no-build-isolation --no-deps -e .
echo "Done!"
