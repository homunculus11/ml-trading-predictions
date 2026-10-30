# =====================================================================
#  Deletes the Data folder (all generated trades, intervals, csvs)
#  Terminal only, no GUI.
# =====================================================================

import os
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'Data')


def main():
    if os.path.isdir(DATA_DIR):
        shutil.rmtree(DATA_DIR)
        print(f'Deleted: {DATA_DIR}')
    else:
        print(f'Nothing to delete: {DATA_DIR} does not exist')


if __name__ == '__main__':
    main()
