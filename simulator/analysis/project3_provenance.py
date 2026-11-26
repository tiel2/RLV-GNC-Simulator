"""Portable source snapshots and explicit provenance for Project 3 executions."""
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
TIMING_SCOPE={
    'execution':'synchronous_guidance_calls_in_simulated_time',
    'budget_enforcement':'cooperative_solver_checks_and_result_rejection_after_measured_budget',
    'hard_wall_clock_preemption':False,
    'computation_delay_advances_dynamics':False,
    'missed_control_deadlines_simulated':False,
    'flight_computer_realtime_guarantee':False,
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temporary.replace(path)


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def source_files(root=ROOT):
    files=[]
    for directory in ('analysis','f9sim','tests'):
        files.extend((root/directory).rglob('*.py'))
    files.extend(p for p in (root/'data').rglob('*') if p.is_file())
    files.extend(root/p for p in ('requirements.txt','run.py') if (root/p).exists())
    return sorted(p for p in files if '__pycache__' not in p.parts)


def source_identity(root=ROOT):
    files={str(p.relative_to(root)):sha256(p) for p in source_files(root)}
    revision=None
    try:
        result=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True,check=True)
        revision=result.stdout.strip()
    except (FileNotFoundError,subprocess.CalledProcessError):
        pass
    return {'sha256':object_hash(files),'files':files,'git_revision':revision,
            'identity_rule':'sha256_of_sorted_relative_path_and_file_hash_map'}


def environment():
    packages={d.metadata['Name']:d.version for d in metadata.distributions() if d.metadata.get('Name')}
    return {'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
            'machine':platform.machine(),'cpu_count':os.cpu_count(),
            'affinity_cpus':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
            'packages':dict(sorted(packages.items(),key=lambda item:item[0].lower())),
            'thread_environment':{name:os.environ.get(name) for name in
                                  ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}}


def snapshot(output,root=ROOT):
    identity=source_identity(root)
    destination=Path(output)/'source_snapshot'
    for name in identity['files']:
        target=destination/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/name,target)
    write_json(Path(output)/'source_identity.json',identity)
    return identity


def inventory(folder):
    folder=Path(folder)
    return {str(p.relative_to(folder)):{'sha256':sha256(p),'bytes':p.stat().st_size}
            for p in sorted(folder.rglob('*')) if p.is_file()
            and p.name not in ('run_manifest.json','execution.log') and not p.name.endswith('.tmp')}


def original_provenance(folder):
    path=Path(folder)/'run_manifest.json'
    if path.exists():
        try:
            value=json.loads(path.read_text())
            if isinstance(value,dict) and value.get('schema_version')==1 and value.get('original_code_status')=='recorded_at_execution':
                return {'original_code_status':'recorded_at_execution','source_sha256':value['source_sha256'],
                        'manifest_sha256':sha256(path),'execution_status':value.get('execution_status')}
        except (ValueError,OSError,KeyError,TypeError) as error:
            return {'original_code_status':'unknown','source_sha256':None,
                    'original_manifest_error':type(error).__name__+': '+str(error)}
    return {'original_code_status':'unknown','source_sha256':None,
            'explanation':'No original execution manifest; hashes measured during import identify input bytes, not historical code.'}
