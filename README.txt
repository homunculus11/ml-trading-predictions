CRYPTO PREDICTOR - quick start
==============================

1. Install Python 3.9+ and the libraries (once):
       pip install -r requirements.txt

2. (Optional) edit configurations.txt - trade, dates, interval.
   TIP: set finishDate to YESTERDAY or earlier. The generator never
   touches an existing .csv, so a .csv of an unfinished day stays
   incomplete forever.

3. Run everything:
       python main.py

   First run : downloads the data, trains the model, shows a prediction.
   Next runs : data + model are verified through the files and skipped,
               only the live prediction runs.

Options:
   python main.py --retrain      force training again
   python main.py --download     run the data generator anyway
   python main.py --no-predict   only prepare data + model

Files:
   data-generator.py  downloads the candles from Binance into Data/
   data-deleter.py    interactive cleaner for the Data folder
   algorithm.py       the full training algorithm (tuning block at the top)
   prediction.py      live Binance call + UP/DOWN forecast
   main.py            runs the steps above, skipping what is already done
   Model/             created automatically (saved model + metadata)

The model is retrained automatically when configurations.txt, the tuning
constants in algorithm.py, or the .csv files change.
