"""Fast local falsification checks for historical acceptance and rollback traces."""
from rebuild import *
from copy import deepcopy
def checks():
    packets={name:load(HERE/(name+'.json'))for _,name in STEPS}
    result=audit(packets)
    reject(not result['same_matched_program']or not result['causal_matches_erased'],'missing controls')
    def test(name,fn):
        d=deepcopy(packets)
        fn(d)
        try:audit(d)
        except ValueError:return
        raise AssertionError(name)
    test('equivalent',lambda d:d['causal']['log'][1].update(equivalent=True))
    test('bad parent',lambda d:d['causal']['log'][1]['cut'].update(parent=[]))
    test('bad rollback',lambda d:d['causal']['log'][2].update(after=[]))
    test('promote alias',lambda d:d['learning']['history'][-1].update(accept=True))
    test('unsafe region',lambda d:d['localized']['log'][0].update(accepted=True))
    test('drop tail',lambda d:d['residual']['log'][0]['chosen'].update(accept=True))
    print('6 corruptions rejected')
if __name__=='__main__':checks()
