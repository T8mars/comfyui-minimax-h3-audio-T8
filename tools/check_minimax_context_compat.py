from pathlib import Path
import argparse, inspect, json, subprocess, sys, types
parser=argparse.ArgumentParser()
parser.add_argument("core")
parser.add_argument("out")
args=parser.parse_args()
root=Path(args.core).resolve()
sys.path.insert(0,str(root))
sys.argv=['verify','--cpu','--disable-comfy-compiler']
import comfy.options
comfy.options.enable_args_parsing()
import comfy.context_windows as cw
from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode as Native
import comfy.conds
import comfy.utils
from comfy.model_base import MiniMaxH3
import torch
assert not torch.cuda.is_initialized()
sha=subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip()


class Patcher:
    def __init__(self):
        self.model_options={}
        self.wrappers={}
    def clone(self):
        return Patcher()
    def add_wrapper_with_key(self,typ,key,fn):
        self.wrappers[key]=fn

def configured(kwargs):
    p=Patcher()
    cfg=Native.execute(p,39,22,'pyramid',False,**kwargs).result[0]
    assert not p.model_options and not p.wrappers
    return cfg

def rows(t):
    return [int(x) for x in t.reshape(-1).tolist()]

schema=Native.GET_SCHEMA()
inputs={i.id:getattr(i,'default',None) for i in schema.inputs}
has='sequential_steps' in inputs
bare=configured({})
handler=bare.model_options['context_handler']
sigmas=torch.tensor([1.,.5,0.])
class Affine:
    @staticmethod
    def noise_scaling(sigma,eps,lat):
        return eps*sigma+lat*(1-sigma)
    @staticmethod
    def inverse_noise_scaling(sigma,state):
        return state
model=object.__new__(MiniMaxH3)
torch.nn.Module.__init__(model)
model.latent_format=types.SimpleNamespace(temporal_downscale_ratio=4)
model.diffusion_model=types.SimpleNamespace(patch_size=(1,2,2))
model.model_sampling=Affine()
v=torch.arange(27,dtype=torch.float32).view(1,1,27,1,1).expand(-1,-1,-1,2,2).contiguous()
a=torch.arange(81,dtype=torch.float32).view(1,1,1,81).expand(-1,-1,2,-1).contiguous()
noise, shapes=comfy.utils.pack_latents([v,a])
model.latent_shapes=shapes
payload={'keyframes':[{'resolved_frame_index':0,'latent':v[:,:,:1]}, {'resolved_frame_index':17,'latent':v[:,:,8:13]}],
    'refs':[{'kind':'image','latent_t':1,'latent':v[:,:,4:5],'ref_audio_t':0},
            {'kind':'video_audio','latent_t':27,'latent':v,'ref_audio_t':81,'audio_latent':a},
            {'kind':'video','latent_t':7,'latent':v[:,:,10:17],'ref_audio_t':0},
            {'kind':'audio','latent_t':0,'ref_audio_t':5,'audio_latent':a[...,-5:]}]}
original={'positive':[{'model_conds':{'minimax_payload':comfy.conds.CONDConstant(payload),
                                      'latent_shapes':comfy.conds.CONDConstant(shapes)}}]}
guider=types.SimpleNamespace(inner_model=model,conds=original)
state=handler._build_window_state(noise,list(original.values()),model)
extra={'model_options':{'context_handler':handler},'seed':3490}
windows=[state.prepare_window(w,model) for w in handler.get_context_windows(model,v,extra['model_options'])]
assert len(windows)>=3, [w.index_list for w in windows]
first,inside=windows[:2]
old_crop_behavior=[]
for window in windows:
    result=model.resize_cond_for_context_window('minimax_payload',original['positive'][0]['model_conds']['minimax_payload'],window,v,None)
    if result is not None:
        frame_refs=result.cond['refs']
        assert torch.equal(frame_refs[0]['latent'],v[:,:,4:5])
        assert torch.equal(frame_refs[2]['latent'],v[:,:,10:17])
        assert torch.equal(frame_refs[3]['audio_latent'],a[...,-5:])
        ctx=window.get_window_for_modality(1)
        if has:
            assert torch.equal(frame_refs[1]['latent'],v[:,:,window.index_list])
            assert torch.equal(frame_refs[1]['audio_latent'],a[...,ctx.index_list])
        old_crop_behavior.append({'video_indices':list(window.index_list),'reference_t':frame_refs[1]['latent_t'],
            'reference_audio_t':frame_refs[1]['ref_audio_t'],'keyframes':[x['resolved_frame_index'] for x in result.cond['keyframes']]})
assert payload['refs'][1]['latent_t']==27 and original['positive'][0]['model_conds']['minimax_payload'].cond is payload
ret={'core':str(root),'sha':sha,'schema_inputs':inputs,'default_wrapper_keys':list(bare.wrappers),'context_width':handler.context_length,
     'overlap':handler.context_overlap,'native_windows':[list(w.index_list) for w in windows],'reference_slices':old_crop_behavior,'cases':[]}
assert 'ContextWindows_sampler_sample' not in bare.wrappers
ret['cases'].append({'mode':'old_saved_graph_default','sequential_steps':getattr(handler,'sequential_steps',0),'warmup_enabled':False})
if has:
    assert inputs['sequential_steps']==0 and inputs['carry_frames']==5
    for carry in (5,22):
        cfg=configured({'sequential_steps':1,'carry_frames':carry})
        h=cfg.model_options['context_handler']
        expected=Native.execute(Patcher(),39,22,'pyramid',False,sequential_steps=1,carry_frames=carry)
        assert h.sequential_carry in (2,7)
        warm=[]
        phases=[]
        def executor(g,s,opt,callback,n,z,mask,_):
            phase='joint' if 'context_handler' in opt['model_options'] else 'warm'
            phases.append(phase)
            if phase=='warm':
                idx=len(warm)
                win=windows[idx]
                assert g.conds is not original
                assert len(s)==2
                if idx>0:
                    mv,ma=comfy.utils.unpack_latents(mask,model.latent_shapes)
                    held_v=len(set(windows[idx-1].index_list).intersection(win.index_list))
                    audio_i=win.get_window_for_modality(1).index_list
                    held_a=len(set(windows[idx-1].get_window_for_modality(1).index_list).intersection(audio_i))
                    assert held_v>0 and held_a>0
                    start=max(0,held_v-h.sequential_carry)
                    assert torch.equal(mv[0,0,:,0,0],torch.tensor([0.0 if start<=k<held_v else 1.0 for k in range(mv.shape[2])]))
                    assert torch.equal(ma[0,0,0],torch.tensor([0.0 if k<held_a else 1.0 for k in range(ma.shape[-1])]))
                    cond=g.conds['positive'][0]['model_conds']
                    assert 'denoise_mask' in cond and 'audio_denoise_mask' in cond
                    assert cond['denoise_mask'].cond.shape[2]==len(win.index_list)
                    assert cond['audio_denoise_mask'].cond.shape[-1]==len(audio_i)
                    warm.append({'held_video':held_v-start,'held_audio':held_a,'window_index':idx,'audio_condition_t':len(audio_i)})
                else:
                    assert mask is None
                    warm.append({'held_video':0,'held_audio':0})
                callback(0,n,z,1)
            else:
                assert g.conds is original and model.latent_shapes==shapes
                assert len(s)==2 and float(s[0])==.5
            return n.clone()
        wrapper=cfg.wrappers['ContextWindows_sampler_sample']
        assert isinstance(wrapper(executor,guider,sigmas,{'model_options':cfg.model_options,'seed':3490},
                                  None,noise,torch.zeros_like(noise),None,True),torch.Tensor)
        assert phases==['warm']*len(windows)+['joint']
        ret['cases'].append({'mode':'sequential_explicit','carry_frames':carry,'phases':phases,'windows':warm})
    # A pre-selected independent video whose length happens to equal
    # the current native target is still auto-cropped by upstream.
    negative={'refs':[{'kind':'video','latent_t':27,'latent':v.clone()+300,'ref_audio_t':0}]}
    scoped=model.resize_cond_for_context_window('minimax_payload',comfy.conds.CONDConstant(negative),inside,v,None)
    assert scoped.cond['refs'][0]['latent_t']==len(inside.index_list)<27
    ret['ref2va_double_crop_negative']={'raw_selected_t':27,'native_new_window_t':scoped.cond['refs'][0]['latent_t'],
        'note':'Shape coincidence activates upstream timeline slicing. This is not a failure of unmodified T8 chunked route.'}
assert not torch.cuda.is_initialized()
Path(args.out).write_text(json.dumps(ret,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'core':sha,'verified_cases':ret['cases'],'reference_windows':len(old_crop_behavior)},ensure_ascii=False))
