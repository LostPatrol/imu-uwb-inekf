"""Development set, fixed cues and common branch budgets across physical updates."""
from observational_trials import *
from opportunity import REPEAT, DIRECTION, SPEED, ALWAYS, RECOVER

CASES.update({'Repeat':(REPEAT,1),'Directional':(REPEAT|DIRECTION,1),
              'Speed':(SPEED,1),'Unconditional':(SPEED|ALWAYS,1),
              'Combined':(REPEAT|DIRECTION|SPEED,1),
              'Physical':(SPEED,0),'ESKF':(BASE,0),'Recover':(RECOVER,1)})

if __name__=='__main__':
    lock()
    if 'velocity' in __import__('sys').argv:
        save(legacy(),['Speed'],'velocity')
    elif 'recover' in __import__('sys').argv:
        save(pd.concat([legacy(),extra()],ignore_index=True),['Recover'],'online')
    elif 'external' in __import__('sys').argv:
        save(extra(),['ESKF','Physical'],'external_controls')
    else:
        df = legacy().sort_values('file').groupby(['dataset','restart']).head(2)
        check = pd.concat([extra(),df],ignore_index=True)
        save(check,['Repeat','Directional','Speed','Unconditional','Combined'],'development')
