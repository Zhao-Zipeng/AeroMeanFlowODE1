"""Scientific checks: MFI parity, geometry-aware coverage, grouping, one step."""
import ast,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from model import Config,Policy,mfi_loss,metrics,cost,task_loss

class Tests(unittest.TestCase):
    def test_mfi_matches_project_value_and_gradients(self):
        # Extract only the real project function without importing training/ROS dependencies.
        text=(Path(__file__).resolve().parent.parent/'loss/meanflow_loss.py').read_text()
        tree=ast.parse(text);f=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name=='meanflow_identity_loss')
        env={'torch':torch,'DIMENSIONS':('x','y')}
        exec(compile(ast.Module(body=[f],type_ignores=[]),'<project MFI>','exec'),env)
        cfg=Config();torch.manual_seed(11);p=Policy(cfg)
        # Nonzero output verifies the JVP term, unlike the zero-initialized special case.
        torch.nn.init.normal_(p.output.weight,std=.1)
        a=torch.randn(5,2);e=torch.randn(5,2);t=torch.rand(5,1)
        value=mfi_loss(p,a,e,t,cfg);grad=torch.autograd.grad(value,list(p.parameters()),retain_graph=True)
        class Wrapper:
            def terminal(self,condition,x,time):return p(x,time)
        c=SimpleNamespace(meanflow_epsilon=cfg.epsilon,meanflow_adaptive_power=cfg.adaptive_power)
        other,*_=env['meanflow_identity_loss'](Wrapper(),torch.zeros(5,1),a[:,None,None],e[:,None,None],t[:,None,None],torch.ones(5,1,dtype=torch.bool),c)
        grad2=torch.autograd.grad(other,list(p.parameters()))
        torch.testing.assert_close(value,other)
        for x,y in zip(grad,grad2):torch.testing.assert_close(x,y)

    def test_far_samples_do_not_count_as_modes(self):
        cfg=Config();m=metrics(np.tile([[10.,10.]],(cfg.k,1)),cfg,'equal')
        self.assertEqual(m['mode_coverage'],0);self.assertEqual(m['valid_fraction'],0)

    def test_three_centers_and_k_grouping(self):
        cfg=Config();x=np.repeat(np.array(cfg.centers),cfg.k,axis=0)
        m=metrics(x,cfg,'equal');self.assertEqual(m['mode_coverage'],3)
        self.assertEqual(m['any_valid_k'],1);self.assertEqual(m['valid_fraction'],1)
        self.assertAlmostEqual(m['mode_tv'],0)
        c=cost(torch.tensor(cfg.centers),cfg,'equal')
        torch.testing.assert_close(c,c[0].expand_as(c),atol=1e-6,rtol=1e-5)

    def test_one_forward_for_k_candidates(self):
        cfg=Config();p=Policy(cfg);calls=[]
        h=p.output.register_forward_hook(lambda *args:calls.append(1))
        sample=p.sample(torch.randn(3,cfg.k,2));h.remove()
        self.assertEqual(sample.shape,(3,cfg.k,2));self.assertEqual(len(calls),1)

    def test_task_gradients_are_finite(self):
        cfg=Config();a=torch.randn(5,cfg.k,2,requires_grad=True)
        for scenario in cfg.scenarios:
            g=torch.autograd.grad(task_loss(a,cfg,scenario),a,retain_graph=True)[0]
            self.assertTrue(torch.isfinite(g).all())

if __name__=='__main__':unittest.main()
