"""Semantic checks: offsets, nested entities, directional/strict scoring, leakage."""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import traditional_baseline as b

class BaselineSemantics(unittest.TestCase):
    def setUp(self):
        self.gold=[dict(doc_key='doc',sentences=[['Intro','.'],['neural','network','model']],
            ner=[[],[[2,4,'Method'],[3,3,'OtherScientificTerm']]],
            relations=[[],[[2,4,3,3,'FEATURE-OF']]])]

    def test_nested_entities_and_document_offsets(self):
        b.validate(self.gold)
        meta=[(0,1,2,4),(0,1,3,3)]
        p=b.decode_ner(self.gold,meta,np.array([[.9,.05,.05],[.05,.9,.05]]),['Method','OtherScientificTerm','NIL'],.5)
        self.assertEqual(p[0]['predicted_ner'][1],self.gold[0]['ner'][1])
        self.assertEqual(b.score(self.gold,p)['ent']['f1'],100.)

    def test_symmetric_once_and_directional_strict(self):
        g=copy.deepcopy(self.gold);g[0]['relations'][1][0][-1]='COMPARE'
        p=copy.deepcopy(g);p[0]['predicted_ner']=copy.deepcopy(p[0]['ner'])
        p[0]['predicted_rel']=[[],[[3,3,2,4,'COMPARE'],[2,4,3,3,'COMPARE']]]
        self.assertEqual(b.score(g,p)['relplus']['f1'],100.)
        self.assertEqual(b.score(g,p)['rel']['pred'],1)
        p[0]['predicted_ner'][1][0][2]='Task'
        self.assertEqual(b.score(g,p)['rel']['f1'],100.)
        self.assertEqual(b.score(g,p)['relplus']['f1'],0.)
        g[0]['relations'][1][0][-1]='USED-FOR';p[0]['predicted_rel']=[[],[[3,3,2,4,'USED-FOR']]]
        self.assertEqual(b.score(g,p)['rel']['f1'],0.)

    def test_feature_training_and_inference_do_not_use_gold(self):
        class FakeVectorizer:
            def transform(self,features):return features
        class FakeNER:
            def predict_proba(self,features):return np.tile([.9,.1],(len(features),1))
        class FakeRE:
            classes_=np.array(['NIL','USED-FOR'])
            def decision_function(self,features):return np.tile([0.,1.],(len(features),1))
        def run(ds):
            meta,p=b.ner_probabilities(ds,FakeVectorizer(),FakeNER(),3)
            pred=b.decode_ner(ds,meta,p,['Method','NIL'],.5)
            return b.predict_relations(pred,FakeVectorizer(),FakeRE())
        first=run(self.gold);changed=copy.deepcopy(self.gold)
        changed[0]['ner']=[[],[]];changed[0]['relations']=[[],[]]
        second=run(changed)
        self.assertEqual(first[0]['predicted_ner'],second[0]['predicted_ner'])
        self.assertEqual(first[0]['predicted_rel'],second[0]['predicted_rel'])

    def test_reader_accepts_pretty_concatenated_json(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'data.json';p.write_text(json.dumps(self.gold[0],indent=2)+'\n'+json.dumps(self.gold[0]),encoding='utf-8')
            self.assertEqual(len(b.read_docs(p)),2)

    def test_direction_labels_and_training_nesting(self):
        f,y,s=b.relation_training(self.gold)
        self.assertEqual(y.tolist(),['FEATURE-OF'])
        self.assertEqual(f[0]['nested'],'True')
        g=copy.deepcopy(self.gold);g[0]['relations'][1]=[[3,3,2,4,'FEATURE-OF']]
        self.assertEqual(b.relation_training(g)[1].tolist(),['FEATURE-OF__REVERSE'])

if __name__=='__main__':unittest.main()
