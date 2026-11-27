"""Standalone PyTorch forward for Pythia-14M (GPTNeoX), no Transformers dependency.
Compatible GPTNeoX architecture, checkpoint strictly validated before loading.
CPU execution is validated in this project; tensors follow the chosen device.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
import json
from pathlib import Path
class PythiaBlock(nn.Module):
 def __init__(self,h,n,inter,rot,eps):
  super().__init__();self.h=h;self.n=n;self.d=h//n;self.rot=rot
  self.input_layernorm=nn.LayerNorm(h,eps=eps)
  self.post_attention_layernorm=nn.LayerNorm(h,eps=eps)
  self.attention=nn.Module();self.attention.query_key_value=nn.Linear(h,3*h,bias=True)
  self.attention.dense=nn.Linear(h,h,bias=True)
  self.mlp=nn.Module();self.mlp.dense_h_to_4h=nn.Linear(h,inter,bias=True)
  self.mlp.dense_4h_to_h=nn.Linear(inter,h,bias=True)
 def forward(self,x,cos,sin):
  b,s,h=x.shape
  qkv=self.attention.query_key_value(self.input_layernorm(x)).view(b,s,self.n,3*self.d)
  q,k,v=torch.split(qkv,self.d,dim=-1)
  q=q.permute(0,2,1,3);k=k.permute(0,2,1,3);v=v.permute(0,2,1,3)
  cos=cos.to(dtype=q.dtype);sin=sin.to(dtype=q.dtype)
  rq,rb=q[...,:self.rot],q[...,self.rot:];rk,kb=k[...,:self.rot],k[...,self.rot:]
  def rotate_half(t):
   t1,t2=t.chunk(2,dim=-1);return torch.cat((-t2,t1),dim=-1)
  q=torch.cat((rq*cos+rotate_half(rq)*sin,rb),dim=-1)
  k=torch.cat((rk*cos+rotate_half(rk)*sin,kb),dim=-1)
  a=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0).transpose(1,2).contiguous().view(b,s,h)
  att=self.attention.dense(a)
  mlp=self.mlp.dense_4h_to_h(F.gelu(self.mlp.dense_h_to_4h(self.post_attention_layernorm(x))))
  return x+att+mlp
class GPTNeoX(nn.Module):
 def __init__(self,config):
  super().__init__();cfg=config;h=cfg['hidden_size'];n=cfg['num_attention_heads'];d=h//n
  assert cfg['use_parallel_residual'] and not cfg['attention_dropout'] and not cfg['hidden_dropout']
  self.d=d;self.rot=int(d*cfg['partial_rotary_factor']);self.theta=cfg.get('rope_theta',10000.0)
  self.gpt_neox=nn.Module();self.gpt_neox.embed_in=nn.Embedding(cfg['vocab_size'],h)
  self.gpt_neox.layers=nn.ModuleList([PythiaBlock(h,n,cfg['intermediate_size'],self.rot,cfg['layer_norm_eps']) for _ in range(cfg['num_hidden_layers'])]);self.gpt_neox.final_layer_norm=nn.LayerNorm(h,eps=cfg['layer_norm_eps'])
  self.embed_out=nn.Linear(h,cfg['vocab_size'],bias=False)
  self.max_ctx=cfg['max_position_embeddings'];self.config=cfg
 def hidden(self,ids):
  assert ids.ndim==2 and ids.shape[1]<=self.max_ctx
  s=ids.shape[1]
  p=torch.arange(0,s,device=ids.device,dtype=torch.float32)
  inv=1/(self.theta**(torch.arange(0,self.rot,2,dtype=torch.float32,device=ids.device)/self.rot))
  freqs=torch.outer(p,inv);angles=torch.cat([freqs,freqs],dim=-1)
  # HF GPTNeoX rotary precision uses fp32 for cos/sin in eager model
  cos=angles.cos()[None,None,:,:];sin=angles.sin()[None,None,:,:]
  x=self.gpt_neox.embed_in(ids)
  for b in self.gpt_neox.layers:x=b(x,cos,sin)
  return self.gpt_neox.final_layer_norm(x)
 def forward(self,ids,prediction_positions=None):
  h=self.hidden(ids)
  if prediction_positions is not None:
   h=h[:,prediction_positions,:]
  return self.embed_out(h)

def load_original(path):
 path=Path(path);c=json.loads((path/'config.json').read_text());m=GPTNeoX(c)
 sd=load_file(path/'model.safetensors',device='cpu')
 missing,unexpected=m.load_state_dict(sd,strict=True)
 assert not missing and not unexpected
 assert sum(p.numel() for p in m.parameters())==14067712
 return m
