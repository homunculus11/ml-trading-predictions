# =====================================================================
#  Data folder deleter  (terminal only, no GUI)
#
#  Interactive menu to delete what data-generator.py downloaded:
#    - [0] deletes the WHOLE Data folder in one go, or
#    - walk inside it (folder -> subfolder -> ... -> subfolder) and
#      delete any subfolder or .csv file selected by number.
#  Every deletion first asks for a typed 'yes' confirmation.
#  Nothing outside the Data folder can ever be deleted.
# =====================================================================

import os
import shutil
import sys

# ---------------------------------------------------------------
#  Terminal colours (ANSI) - every print statement is colour coded:
#    GREEN   = successful deletions
#    YELLOW  = cancelled actions / warnings
#    RED     = deletion warnings and errors
#    CYAN    = paths and information lines
#    MAGENTA = headers and banners
# ---------------------------------------------------------------
os.system('')               # enables ANSI colour codes on Windows consoles
RESET = '\033[0m'
BOLD = '\033[1m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
CYAN = '\033[96m'
MAGENTA = '\033[95m'

CLEAR_SCREEN = '\033[2J\033[H'   # clears the terminal, cursor back home

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'Data')

STATS = {'count': 0, 'bytes': 0}    # everything deleted in one session


# ---------------------------------------------------------------
#  Small helpers: sizes, listing, user input
# ---------------------------------------------------------------
def format_size(size_bytes):
    """Turns a number of bytes into a short readable string ('2.1 MB')."""
    size = float(size_bytes)
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if size < 1024 or unit == 'TB':
            if unit == 'B':
                return f'{int(size)} B'
            return f'{size:.1f} {unit}'
        size /= 1024


def get_size(path):
    """Total size in bytes of a file or of a whole folder (recursively)."""
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for filename in filenames:
            total += os.path.getsize(os.path.join(dirpath, filename))
    return total


def count_files(path):
    """Number of files inside a folder, counting every subfolder too."""
    total = 0
    for _dirpath, _dirnames, filenames in os.walk(path):
        total += len(filenames)
    return total


def list_entries(path):
    """Sorted subfolder names and file names of one directory."""
    all_names = os.listdir(path)
    dirs = sorted((name for name in all_names
                   if os.path.isdir(os.path.join(path, name))), key=str.lower)
    files = sorted((name for name in all_names
                    if os.path.isfile(os.path.join(path, name))), key=str.lower)
    return dirs, files


def read_choice(prompt):
    """input() that returns None on Ctrl+C / Ctrl+Z / closed input,
    so every menu can quit or cancel safely instead of looping forever."""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def pause():
    """Waits for Enter so the user can read the result before redraw."""
    try:
        input(f'{CYAN}Press Enter to continue...{RESET}')
    except (EOFError, KeyboardInterrupt):
        pass


# ---------------------------------------------------------------
#  Screen rendering
# ---------------------------------------------------------------
def render_screen(current_path, dirs, files):
    """Clears the terminal and draws the header + the numbered items."""
    sys.stdout.write(CLEAR_SCREEN)
    print(f'{BOLD}{MAGENTA}' + '=' * 78 + RESET)
    print(f'{BOLD}{MAGENTA}' + ' DATA DELETER '.center(78, '=') + RESET)
    print(f'{BOLD}{MAGENTA}' + '=' * 78 + RESET)
    print(f'{CYAN}Current location : {os.path.relpath(current_path, BASE_DIR)}{RESET}')
    print(f'{CYAN}Contents         : {len(dirs)} folder(s), {len(files)} file(s) '
          f'| size: {format_size(get_size(current_path))}{RESET}')
    print()

    if not dirs and not files:
        print(f'{YELLOW}  (this folder is empty - only [0], [b] and [q] work here){RESET}')
        print()
        return

    name_width = max(len(name) for name in dirs + files)
    index = 0
    for name in dirs:
        index += 1
        full = os.path.join(current_path, name)
        print(f'  [{index:>3}] {name.ljust(name_width)}  <folder>  '
              f'{format_size(get_size(full)):>12}  ({count_files(full)} files)')
    for name in files:
        index += 1
        full = os.path.join(current_path, name)
        print(f'  [{index:>3}] {name.ljust(name_width)}  <file>    '
              f'{format_size(get_size(full)):>12}')
    print()


# ---------------------------------------------------------------
#  Deletion with confirmation
# ---------------------------------------------------------------
def confirm_deletion(target_path, target_size):
    """Prints the red warning box. Returns True only if the user
    types exactly 'yes'."""
    if os.path.isdir(target_path):
        details = f'folder with {count_files(target_path)} file(s) inside'
    else:
        details = 'single file'
    print()
    print(f'{RED}{BOLD}' + '=' * 78 + RESET)
    print(f'{RED}{BOLD}  WARNING - PERMANENT DELETION{RESET}')
    print(f'{RED}  Target : {os.path.relpath(target_path, BASE_DIR)}{RESET}')
    print(f'{RED}  Type   : {details} | size: {format_size(target_size)}{RESET}')
    print(f'{RED}  This cannot be undone.{RESET}')
    print(f'{RED}{BOLD}' + '=' * 78 + RESET)
    answer = read_choice(f"{RED}  Type 'yes' to confirm, or anything else to cancel: {RESET}")
    return bool(answer) and answer.lower() == 'yes'


def delete_target(target_path):
    """Confirms, then deletes a folder or a file. Updates STATS.
    Returns True only when something was really deleted."""
    target_size = get_size(target_path)
    if not confirm_deletion(target_path, target_size):
        print(f'{YELLOW}Cancelled - nothing was deleted{RESET}')
        return False
    try:
        if os.path.isdir(target_path):
            shutil.rmtree(target_path)
        else:
            os.remove(target_path)
    except OSError as error:
        print(f'{RED}ERROR - deletion failed: {error}{RESET}')
        print(f'{YELLOW}Tip: close the file/folder if it is open in another '
              f'program, then try again{RESET}')
        return False
    STATS['count'] += 1
    STATS['bytes'] += target_size
    print(f'{GREEN}Deleted: {os.path.relpath(target_path, BASE_DIR)} '
          f'({format_size(target_size)} freed){RESET}')
    return True


# ---------------------------------------------------------------
#  Menus
# ---------------------------------------------------------------
def select_item_action(entry_path):
    """Menu shown after picking a numbered item: open it (folders only)
    or delete it. Returns 'open', 'deleted' or None (cancel / failure)."""
    is_dir = os.path.isdir(entry_path)
    kind = 'FOLDER' if is_dir else 'FILE'
    while True:
        print()
        print(f'{CYAN}You selected the {kind}: '
              f'{os.path.relpath(entry_path, BASE_DIR)} '
              f'({format_size(get_size(entry_path))}){RESET}')
        print(f'{MAGENTA}' + '-' * 78 + RESET)
        if is_dir:
            print('  [1] Open this folder (go inside)')
            print('  [2] DELETE this folder permanently')
            print('  [0] Cancel - back to the menu')
        else:
            print('  [1] DELETE this file permanently')
            print('  [0] Cancel - back to the menu')
        print(f'{MAGENTA}' + '-' * 78 + RESET)
        choice = read_choice('Select an option: ')
        if choice is None or choice == '0':   # Ctrl+C counts as cancel too
            return None
        if is_dir and choice == '1':
            return 'open'
        if choice == '2' or (not is_dir and choice == '1'):
            if delete_target(entry_path):
                pause()
                return 'deleted'
            pause()
            return None
        print(f'{YELLOW}Invalid option, please try again{RESET}')


def browse(current_path):
    """The main walking loop for one folder: renders it, reads the
    user's choice and reacts. Returns 'quit', 'back' or 'deleted'."""
    while True:
        dirs, files = list_entries(current_path)
        render_screen(current_path, dirs, files)

        rel_path = os.path.relpath(current_path, BASE_DIR)
        print(f'{MAGENTA}' + '-' * 78 + RESET)
        print(f'  [0] DELETE this whole folder ({rel_path})')
        if current_path != DATA_DIR:
            print('  [b] Back to the previous folder')
        print('  [q] Quit the deleter')
        print(f'{MAGENTA}' + '-' * 78 + RESET)
        choice = read_choice('Select an item number or an option: ')
        if choice is None:          # Ctrl+C or closed input -> quit safely
            return 'quit'
        choice = choice.lower()

        if choice == 'q':
            return 'quit'
        if choice == 'b' and current_path != DATA_DIR:
            return 'back'
        if choice == '0':
            delete_target(current_path)
            if not os.path.isdir(current_path):
                return 'deleted'     # this folder is gone -> parent refreshes
            pause()
            continue
        if choice.isdigit():
            index = int(choice)
            if 1 <= index <= len(dirs) + len(files):
                if index <= len(dirs):
                    entry_path = os.path.join(current_path, dirs[index - 1])
                else:
                    entry_path = os.path.join(current_path,
                                              files[index - 1 - len(dirs)])
                action = select_item_action(entry_path)
                if action == 'open':
                    result = browse(entry_path)
                    if result == 'quit':
                        return 'quit'
                continue
        print(f'{YELLOW}Invalid option, please try again{RESET}')
        pause()


# ---------------------------------------------------------------
#  Main
# ---------------------------------------------------------------
def main():
    if not os.path.isdir(DATA_DIR):
        print(f'{YELLOW}Nothing to delete: the Data folder does not exist '
              f'({os.path.relpath(DATA_DIR, BASE_DIR)}){RESET}')
        return

    result = browse(DATA_DIR)

    print(f'{BOLD}{MAGENTA}' + '=' * 78 + RESET)
    if result == 'deleted':
        print(f'{GREEN}The Data folder has been completely deleted{RESET}')
    else:
        print(f'{GREEN}Session closed - nothing else was deleted{RESET}')
    print(f'{CYAN}Items deleted this session : {STATS["count"]}{RESET}')
    print(f'{CYAN}Space freed this session   : {format_size(STATS["bytes"])}{RESET}')
    print(f'{BOLD}{MAGENTA}' + '=' * 78 + RESET)


if __name__ == '__main__':
    main()