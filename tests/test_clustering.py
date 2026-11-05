import unittest
import numpy as np
import pandas as pd
from src.clustering.data import make_features
from src.clustering.preprocessing import build_preprocessor

class PipelineTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({'LeadTime':[0,100,20], 'StaysInWeekNights':[1,4,2],
            'StaysInWeekendNights':[0,2,0], 'Adults':[1,2,2], 'Children':[0,np.nan,1],
            'Babies':[0,0,1], 'Meal':['BB','SC','Undefined'],
            'MarketSegment':['Direct','Online TA','Direct'],
            'CustomerType':['Transient']*3, 'ReservedRoomType':['A','A','B']})
    def test_outcome_independence(self):
        a=self.frame(); b=a.copy()
        for col in ['IsCanceled','ADR','ReservationStatus','ReservationStatusDate','DepositType']:
            a[col]=0; b[col]='changed outcome'
        pd.testing.assert_frame_equal(make_features(a),make_features(b))
        self.assertEqual(make_features(a).TotalNights.tolist(),[1,6,2])
    def test_missing_and_unseen_category(self):
        x=make_features(self.frame()); p=build_preprocessor(); z=p.fit_transform(x)
        self.assertTrue(np.isfinite(z).all())
        y=x.iloc[[0]].copy(); y['Meal']='Unseen'; y['Children']=np.nan
        self.assertTrue(np.isfinite(p.transform(y)).all())
        self.assertEqual(p.transform(y).shape[1],z.shape[1])
    def test_negative_rejected(self):
        a=self.frame(); a.loc[0,'Adults']=-1
        with self.assertRaises(ValueError): make_features(a)

    def test_nonfinite_fractional_and_empty_rejected(self):
        for value in [np.inf, 1.5]:
            a=self.frame(); a['Adults']=a.Adults.astype(float); a.loc[0,'Adults']=value
            with self.assertRaises(ValueError): make_features(a)
        a=self.frame(); a['Children']=np.nan
        with self.assertRaises(ValueError): make_features(a)

if __name__ == '__main__': unittest.main()
