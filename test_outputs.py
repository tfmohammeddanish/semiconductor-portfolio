import unittest,sqlite3,json,pandas as pd
from pathlib import Path
P=Path(__file__).parent
class Checks(unittest.TestCase):
 def test_data(self):
  d=pd.read_csv(P/'orders.csv');self.assertEqual(len(d),10000);self.assertEqual(d.month.nunique(),36);self.assertEqual(d['product'].nunique(),5);self.assertEqual(d.anomaly.sum(),100)
 def test_sql(self):
  with sqlite3.connect(P/'demand.db') as c: self.assertEqual(c.execute('select count(*) from orders').fetchone()[0],10000)
 def test_forecast(self):
  f=pd.read_csv(P/'forecast.csv');self.assertEqual(f.month.tolist(),[33,34,35]);self.assertFalse(f.isna().any().any())
 def test_anomaly(self):
  d=pd.read_csv(P/'segments.csv');t=d[d.month>=27];m=json.loads((P/'metrics.json').read_text())['anomaly'];self.assertEqual(int((t.flag & (t.anomaly==1)).sum()),m['test_detected'])
if __name__=='__main__':unittest.main()
