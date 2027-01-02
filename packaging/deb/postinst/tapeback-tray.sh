#!/bin/sh
set -e
/opt/tapeback/venv/bin/pip install --quiet --upgrade \
    'dbus-next>=0.2.3,<1'
if [ -n "${2:-}" ]; then  # the version upgraded from
    echo "If the tray is running, quit it and run 'tapeback tray' again:"
    echo "the old one makes no notes any more."
fi
