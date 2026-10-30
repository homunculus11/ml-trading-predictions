# =====================================================================
#  Deletes the Data folder (all generated trades, intervals, csvs)
#  Terminal only, no GUI.
# =====================================================================

import os
import shutil

RESET = '\033[0m'
GREEN = '\033[92m'
RED = '\033[91m'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'Data')


def main():
    if os.path.isdir(DATA_DIR):
        shutil.rmtree(DATA_DIR)
        print(f'{GREEN}Deleted: {DATA_DIR}{RESET}')
    else:
        print(f'{RED}Nothing to delete: {DATA_DIR} does not exist{RESET}')


if __name__ == '__main__':
    main()
