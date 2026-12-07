"""Opt-in, append-only nodes for explicit actor part tracking and RGB recovery."""
from comfy_api.latest import io
import folder_paths

from .actor_part_repair import PARTS, apply_candidate, build_scope, restore_source
from .nodes_multiface_refine_advanced import IdentityAssignmentIO


CATEGORY='T8/MiniMax H3/Quality/Experimental/Actor Parts'
ScopeIO=io.Custom('H3_T8_ACTOR_PART_SCOPE')
AppliedIO=io.Custom('H3_T8_ACTOR_PART_APPLIED')


class MiniMaxH3ActorPartScopeT8Advanced(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .nodes_optical_flow_advanced import _model_names
        return io.Schema(node_id='MiniMaxH3ActorPartScopeT8Advanced',display_name='H3 Actor Parts · Scope / 人脸双手选区 (T8)',
            description=('Choose a verified shot-local actor and explicitly mark each chosen body part. A repair mask is only a proposal; '
                         'tracking never replaces the actor identity, and every pixel of other-person protection stays excluded.'),
            category=CATEGORY,is_experimental=True,inputs=[
                io.Image.Input('frames'),io.String.Input('character_id',default='Character_A'),
                io.Int.Input('shot_id',default=0,min=0),io.Int.Input('shot_start',default=0,min=0),
                io.Int.Input('shot_out',default=22,min=1,tooltip='Absolute last frame not included.'),
                io.Int.Input('window_in',default=0,min=0),
                io.Int.Input('window_out',default=22,min=1,tooltip='Shot-local last frame not included.'),
                *[io.Boolean.Input(part,default=part=='face',tooltip='Left and right are the actor’s own sides.') for part in PARTS],
                io.String.Input('anchors_json',multiline=True,default='[{"part":"face","frame":0,"state":"visible","box":[0.3,0.2,0.5,0.5]}]',
                                tooltip='Use integer shot-local frames. Mark occluded without a box and reconfirm later frames if tracking is lost.'),
                io.Combo.Input('model_name',options=_model_names() or ['']),
                io.Combo.Input('model_type',options=['raft_small','raft_large']),
                io.Float.Input('minimum_confidence',default=.30,min=.01,max=1.,step=.01),
                io.Float.Input('scene_cut_threshold',default=.28,min=.01,max=1.,step=.01),
                IdentityAssignmentIO.Input('identity_assignment',optional=True),io.Mask.Input('target_actor',optional=True),
                io.Mask.Input('protected_people',optional=True,tooltip='With no assignment, connect separate full-source masks of this person and all protected people.'),
            ],outputs=[ScopeIO.Output('scope'),io.Image.Output('source_window'),io.Mask.Output('edit_mask'),
                       io.Image.Output('review_preview'),io.String.Output('report_json')])

    @classmethod
    def execute(cls,model_name,model_type,face,left_hand,right_hand,**kwargs):
        parts=[part for part,enable in zip(PARTS,(face,left_hand,right_hand),strict=True) if enable]
        checkpoint=folder_paths.get_full_path_or_raise('optical_flow',model_name) if model_name else None
        return io.NodeOutput(*build_scope(parts=parts,checkpoint=checkpoint,model_type=model_type,**kwargs))


class MiniMaxH3ActorPartApplyT8Advanced(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='MiniMaxH3ActorPartApplyT8Advanced',display_name='H3 Actor Parts · Apply / 区外原声保护回贴 (T8)',
            description=('Confirm one externally generated matching RGB repair window. Everything outside the verified part mask is copied from '
                         'the exact original, and optional AUDIO is passed through unchanged.'),category=CATEGORY,is_experimental=True,
            inputs=[io.Image.Input('frames'),io.Image.Input('candidate'),ScopeIO.Input('plan'),io.Boolean.Input('accept',default=False),
                    io.Audio.Input('source_audio',optional=True),io.Mask.Input('candidate_mask',optional=True)],
            outputs=[io.Image.Output('frames'),io.Audio.Output('original_audio'),AppliedIO.Output('applied'),io.String.Output('report_json')])

    @classmethod
    def execute(cls,**kwargs):
        return io.NodeOutput(*apply_candidate(**kwargs))


class MiniMaxH3ActorPartRestoreT8Advanced(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='MiniMaxH3ActorPartRestoreT8Advanced',display_name='H3 Actor Parts · Restore / 撤回局部返修 (T8)',
            description='Restore the bound original only if current output and audio match the local repair receipt.',category=CATEGORY,is_experimental=True,
            inputs=[io.Image.Input('frames'),io.Image.Input('current'),AppliedIO.Input('state'),io.Audio.Input('source_audio',optional=True)],
            outputs=[io.Image.Output('restored_frames'),io.Audio.Output('original_audio'),io.String.Output('report_json')])

    @classmethod
    def execute(cls,**kwargs):
        return io.NodeOutput(*restore_source(**kwargs))


NODES=[MiniMaxH3ActorPartScopeT8Advanced,MiniMaxH3ActorPartApplyT8Advanced,MiniMaxH3ActorPartRestoreT8Advanced]
