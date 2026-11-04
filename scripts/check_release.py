"""CPU-only source/configuration integrity check; no model downloads or GPU use."""
from pathlib import Path
import json, os, re, sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def check():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    # Import this lightweight file directly; geoalign_wam.utils also imports video IO.
    import importlib.util
    spec=importlib.util.spec_from_file_location('config_resolvers',ROOT/'src/geoalign_wam/utils/config_resolvers.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.register_default_resolvers()
    errors=[];compiled=0
    for p in ROOT.rglob('*.py'):
        if any(part.startswith('.') for part in p.relative_to(ROOT).parts):continue
        try:compile(p.read_text(),str(p),'exec');compiled+=1
        except SyntaxError as e:errors.append(f'{p.relative_to(ROOT)}: {e}')
    recipes={}
    for stage in (1,2):
        with initialize_config_dir(config_dir=str(ROOT/'configs'),version_base='1.3'):
            c=compose(config_name='train',overrides=[f'task=geoalign_ws2c_s{stage}'])
            OmegaConf.resolve(c)
            assert c.data.train.video_size==[224,896]
            assert [x.key for x in c.data.train.shape_meta.images]==['image','wrist_image','image_pointmap','wrist_image_pointmap']
            assert c.model.loss.lambda_align==0.05
            assert c.model.loss.align_detach_4d is (stage==1)
            assert c.model.video_dit_config.in_dim==48
            assert c.model.align_head_config.action_dim==7
            assert c.batch_size==1 and not c.wandb.enabled
            assert c.data.train.val_set_proportion==0.01
            assert c.lora.rank==64 and c.lora.alpha==32
            recipes[f's{stage}']={'detach':c.model.loss.align_detach_4d,'lambda_align':c.model.loss.lambda_align,'video_size':list(c.data.train.video_size)}
    # Dataset roots must resolve correctly for a fresh user's directory.
    old=os.environ.get('GEOALIGN_DATA_ROOT');os.environ['GEOALIGN_DATA_ROOT']='/tmp/geoalign-check-data'
    try:
        with initialize_config_dir(config_dir=str(ROOT/'configs'),version_base='1.3'):
            c=compose(config_name='train',overrides=['task=geoalign_ws2c_s2'])
            assert c.data.train.dataset_dirs[0]=='/tmp/geoalign-check-data/libero_spatial_4d_lerobot_workspace'
    finally:
        if old is None:os.environ.pop('GEOALIGN_DATA_ROOT',None)
        else:os.environ['GEOALIGN_DATA_ROOT']=old
    secrets=re.compile(r'gh[pousr]_[A-Za-z0-9]{24,}|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|sk-[A-Za-z0-9]{32,}')
    binaries={'.pt','.pth','.safetensors','.h5','.hdf5','.npz'}
    files=0
    for p in ROOT.rglob('*'):
        if not p.is_file() or any(x.startswith('.') and x not in {'.github','.gitignore','.env.example'} for x in p.relative_to(ROOT).parts):continue
        files+=1
        if p.suffix in binaries:errors.append('Unexpected model/data binary: '+str(p.relative_to(ROOT)))
        if p.suffix in {'.py','.yaml','.yml','.toml','.md','.json','.sh','.example'}:
            s=p.read_text()
            if secrets.search(s):errors.append('Possible credential in '+str(p.relative_to(ROOT)))
            if p.suffix in {'.py','.yaml','.yml'} and p.name!='check_release.py' and re.search(r'/(?:root|home|workspace\d*|mnt)/',s):
                errors.append('Machine-specific path in '+str(p.relative_to(ROOT)))
    result={'status':'pass' if not errors else 'fail','python_files':compiled,'files_checked':files,'recipes':recipes,'checks':['python_syntax','hydra_composition','path_overrides','layout_and_gradient_contract','credential_patterns','excluded_weights_and_raw_data'],'errors':errors,'full_model_gpu_test':False}
    print(json.dumps(result,indent=2));return 1 if errors else 0

if __name__=='__main__':raise SystemExit(check())
