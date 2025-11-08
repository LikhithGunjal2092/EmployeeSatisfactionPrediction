
run below code in powershell

python3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

if blocked, use below

Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

to train, evaluate and generate report 

python -m scripts.train --data "C:\path\to\Employee_Attrition.csv" --out ".\outputs"

to predict on new rows 

python -m scripts.predict --data "C:\path\to\new_employees.csv" --artifacts ".\outputs" --out ".\scored.csv"

