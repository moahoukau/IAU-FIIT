from pathlib import Path
import numpy as np
import pandas as pd

def fill_categories(data):
    return data.astype('string').fillna('Unknown')

def safe_f_scores(features, target):
    import warnings
    from sklearn.feature_selection import f_classif
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        scores, _ = f_classif(features, target)
    return np.nan_to_num(scores, nan=0.0, posinf=np.finfo(float).max)

from sklearn.base import BaseEstimator, TransformerMixin

class SensorClipper(TransformerMixin, BaseEstimator):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.low_ = X[self.columns].quantile(0.05)
        self.high_ = X[self.columns].quantile(0.95)
        return self

    def transform(self, X):
        data = X.copy()
        data[self.columns] = data[self.columns].clip(self.low_, self.high_, axis=1)
        return data

def add_pressure_gap(X):
    return X.assign(pressure_gap=X['working_pressure'] - X['pressureReservoir'])

def prepare_raw(data_dir):
    data_dir = Path(data_dir)
    units = pd.read_csv(data_dir / 'units.csv', sep=',')
    gateways = pd.read_csv(data_dir / 'gateways.csv', sep=';')
    readings = pd.read_csv(data_dir / 'readings.csv', sep='\t')
    sensors = readings.select_dtypes(include='number').columns.drop('failure', errors='ignore').tolist()
    for frame in [units, gateways, readings]:
        old = frame.id_unit
        num = pd.to_numeric(old.astype('string').str.strip().str.replace(r'^U', '', regex=True), errors='coerce')
        frame['id_unit'] = num.where(num.mod(1).eq(0)).astype('Int64')
        if (old.notna() & frame.id_unit.isna()).any():
            raise ValueError('Unparseable unit ID')
    for frame, col in [(units, 'last_overhaul'), (gateways, 'date_install'), (readings, 'cycleTs')]:
        old = frame[col]
        parsed = pd.Series(pd.NaT, index=frame.index, dtype='datetime64[ns]')
        for fmt in ['%Y-%m-%d', '%Y/%m/%d', '%m/%d/%Y, %H:%M:%S', '%d %b %Y']:
            parsed = parsed.fillna(pd.to_datetime(old, format=fmt, errors='coerce'))
        if (old.notna() & parsed.isna()).any():
            raise ValueError('Unparseable date: ' + col)
        frame[col] = parsed
    for frame in [units, gateways]:
        for col in frame.select_dtypes(include=['object', 'string']).columns:
            frame[col] = frame[col].astype('string').str.strip()
    units['classDuty'] = units.classDuty.str.lower()
    units, gateways, readings = [frame.drop_duplicates().copy() for frame in [units, gateways, readings]]
    linked = gateways.loc[gateways.id_unit.notna()]
    result = readings.merge(units, on='id_unit', how='left', validate='many_to_one', indicator='unit_match')
    result = result.merge(linked, on='id_unit', how='left', validate='many_to_one',
                          suffixes=('_unit', '_gateway'), indicator='gateway_match')
    result['oil_temperature_sentinel_flag'] = result.oil_temperature.eq(-999)
    result.loc[result.oil_temperature_sentinel_flag, 'oil_temperature'] = np.nan
    result[sensors] = result[sensors].replace([np.inf, -np.inf], np.nan)
    result.loc[result.humidity_intake.notna() & ~result.humidity_intake.between(0, 100), 'humidity_intake'] = np.nan
    return result

if __name__ == '__main__':
    import argparse, json, joblib, sys
    # Pickled functions reference this importable module name.
    sys.modules['inference_support'] = sys.modules[__name__]
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent
    metadata = json.loads((bundle / 'metadata.json').read_text(encoding='utf-8'))
    model = joblib.load(bundle / 'model.joblib')
    data = prepare_raw(args.data_dir)
    features = data[metadata['feature_columns']]
    output = data[['id_unit', 'cycleTs']].copy()
    output['predicted_failure'] = model.predict(features)
    class_index = list(model.classes_).index(1)
    output['failure_probability'] = model.predict_proba(features)[:, class_index]
    output.to_csv(args.output, index=False)
    print('Saved', len(output), 'predictions to', args.output)
