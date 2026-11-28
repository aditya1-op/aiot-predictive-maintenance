import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
from web.app import create_app, ROOT
from run_experiment import generate_assets, features, WINDOW, RUL_CAP

class FleetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name) / 'test.db'
        cls.app = create_app(cls.path)
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_prediction_matches_original_pipeline(self):
        model = joblib.load(ROOT/'results/selected_model.joblib')
        assets = generate_assets()
        for a in self.client.get('/api/fleet').json['assets']:
            raw = assets[a['id']][a['cycle']-WINDOW:a['cycle']]
            expected = round(float(np.clip(model.predict(features(raw)[None,:])[0],0,RUL_CAP)),1)
            self.assertEqual(a['rul'], expected)

    def test_replay_boundaries_and_reset(self):
        self.client.post('/api/replay/reset',json={})
        initial = self.client.get('/api/fleet').json['assets']
        self.client.post('/api/replay/step',json={})
        after = self.client.get('/api/fleet').json['assets']
        self.assertTrue(all(b['cycle']==min(a['cycle']+5,a['total_cycles']) for a,b in zip(initial,after)))
        for _ in range(70): self.client.post('/api/replay/step',json={})
        self.assertTrue(all(a['ended'] for a in self.client.get('/api/fleet').json['assets']))
        self.client.post('/api/replay/reset',json={})
        self.assertEqual(initial,self.client.get('/api/fleet').json['assets'])

    def test_ticket_workflow_persistence_and_duplicates(self):
        aid = self.client.get('/api/fleet').json['assets'][0]['id']
        payload = dict(asset_id=aid,title='Inspect bearings',assignee='Aditya')
        response=self.client.post('/api/tickets',json=payload)
        self.assertEqual(response.status_code,201)
        tid=response.json['id']
        self.assertEqual(self.client.post('/api/tickets',json=payload).status_code,409)
        self.assertEqual(self.client.patch(f'/api/tickets/{tid}',json={'status':'completed'}).status_code,400)
        for status in ['in_progress','completed']:
            self.assertEqual(self.client.patch(f'/api/tickets/{tid}',json={'status':status}).status_code,200)
        second=create_app(self.path).test_client()
        self.assertEqual(second.get('/api/fleet').json['tickets'][0]['status'],'completed')
        self.assertEqual(second.post('/api/tickets',json=payload).status_code,201)

    def test_validation_and_origin(self):
        for body in [[],{}, {'asset_id':999,'title':'Inspect'}, {'asset_id':True,'title':'Inspect'}]:
            self.assertEqual(self.client.post('/api/tickets',json=body).status_code,400)
        self.assertEqual(self.client.get('/api/assets/999').status_code,404)
        self.assertEqual(self.client.patch('/api/tickets/999',json={'status':'completed'}).status_code,404)
        self.assertEqual(self.client.post('/api/replay/step',json={},headers={'Origin':'https://other.test'}).status_code,403)
        self.assertEqual(self.client.post('/api/replay/step',data='{}').status_code,415)

    def test_history_and_export(self):
        a=self.client.get('/api/fleet').json['assets'][0]
        history=self.client.get('/api/assets/'+str(a['id'])).json
        self.assertEqual(history['cycles'][-1],a['cycle'])
        self.assertAlmostEqual(history['predictions'][-1],a['rul'],delta=.1)
        export=self.client.get('/api/export')
        self.assertIn('text/csv',export.content_type)
        self.assertEqual(len(export.text.strip().splitlines()),9)
        self.assertIn('synthetic replay',export.text)
        with self.client.get('/') as response:
            self.assertIn('Content-Security-Policy', response.headers)

if __name__=='__main__': unittest.main()
