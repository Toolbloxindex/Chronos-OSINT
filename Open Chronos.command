#!/bin/sh
set -eu
umask 077
here="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
exec "$here/chronos" start "$@"
