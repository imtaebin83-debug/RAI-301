import unittest
from unittest.mock import patch
from types import SimpleNamespace
from custom import vlm

class PrecisionTests(unittest.TestCase):
 def check(self,value,flags):
  torch=SimpleNamespace(float32='fp32',bfloat16='bf16')
  with patch.dict('os.environ',value,clear=True),patch.object(vlm.Path,'read_text',return_value=flags):
   return vlm._cpu_inference_dtype(torch)
 def test_default_is_reference_float32(self):
  self.assertEqual(self.check({},'avx512_bf16'),'fp32')
 def test_explicit_bf16_requires_native_support(self):
  self.assertEqual(self.check({'HAIC_VLM_PRECISION':'bfloat16'},'avx512_bf16'),'bf16')
  self.assertEqual(self.check({'HAIC_VLM_PRECISION':'bfloat16'},'avx2'),'fp32')
 def test_unknown_setting_rejected(self):
  with self.assertRaises(ValueError):self.check({'HAIC_VLM_PRECISION':'typo'},'')
 def test_unreadable_cpu_features_fall_back(self):
  with patch.dict('os.environ',{'HAIC_VLM_PRECISION':'bfloat16'}),patch.object(vlm.Path,'read_text',side_effect=OSError):
   self.assertEqual(vlm._cpu_inference_dtype(SimpleNamespace(float32='fp32')),'fp32')
