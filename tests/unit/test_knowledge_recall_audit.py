from scripts.audit_knowledge_recall import classify_issues
from scripts.regenerate_flywheel_demo import select_failures


def case(expected, actual, *, accepted=True, answerable=True):
    expected = set(expected)
    return {'id':'sample','answerable':answerable,'expected_ids':list(expected),
            'gate':{'accepted':accepted},'strategies':{'hybrid_rerank':{
                'recall_at_10':len(expected.intersection(actual))/len(expected) if expected else None,
                'evidence':[{'chunk_id':value} for value in actual]}}}


def test_two_required_sources_at_ranks_one_and_two_are_not_a_ranking_failure():
    assert classify_issues(case([1,11],[11,1,2])) == []
    assert classify_issues(case([1,11],[11,2,1])) == ['库内证据排名靠后']


def test_recall_miss_and_false_refusal_are_distinct_failures():
    assert classify_issues(case([8],[9,10],accepted=False)) == ['库内证据漏召回','有答案但机械闸拒绝']
    assert classify_issues(case([8],[8,9],accepted=False)) == ['有答案但机械闸拒绝']


def test_replay_excludes_successes_and_unknown_controls():
    good = {**case([1],[1]),'id':'good','issues':[]}
    missed = {**case([8],[10],accepted=False),'id':'miss','issues':['库内证据漏召回']}
    unknown = {**case([],[1],answerable=False),'id':'control','issues':['库外控制机械闸放行，需生成自评检查']}
    assert [row['id'] for row in select_failures({'status':'complete','cases':[good,unknown,missed]},16)] == ['miss']
