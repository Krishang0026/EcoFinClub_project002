"""Run all research and publication stages from a checkout with raw data."""
import subprocess
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
for script in ['audit_data','research','analyze_results','ablations','subgroup_audit','final_study','group_policies','publish_study','verify_project']:
    subprocess.run([sys.executable,str(root/(script+'.py'))],cwd=root,check=True)
