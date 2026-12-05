# Regular package (not namespace): a plain 'utils.py' module anywhere on
# sys.path (e.g. Lseg/utils.py after Lseg's import-fallback appends Lseg/ to
# the path) would otherwise shadow this package in spawned child processes.
