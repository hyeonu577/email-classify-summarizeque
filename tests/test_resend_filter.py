"""재안내 메일을 TRASH로 돌리는 분기를 확인한다. DB와 trash_can은 임시 폴더의 실물을 쓰고 Claude와 분류 모델만 가짜로 바꾼다.

main.py는 gitignore된 constants.json 등을 읽으므로 이 Pi(운영 폴더나 링크를 건 worktree)에서만 돈다.
"""
import datetime
import os
import sqlite3
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import anthropic
import httpx

import main

NOTICE_BODY = '서울대학교 안전환경교육 인식 및 만족도 조사에 참여해 주세요. 선착순 1,000명에게 커피 기프티콘을 드립니다. 응답 기간은 11월 14일까지입니다.'
OTHER_BODY = '11월 정기 세미나는 19동 210호에서 열립니다. 연사는 물리천문학부 교수이며 주제는 은하 형성입니다. 많은 참석 바랍니다.'


def make_email(subject, body=NOTICE_BODY, date='2026-11-02'):
    return {
        'subject': subject,
        'sender': '환경안전원 <safety@snu.ac.kr>',
        'receiver': ['me@snu.ac.kr'],
        'date': date,
        'datetime': 'Nov 02, 2026, at 10:00 AM',
        'body': body,
        'event_body': body,
        'to_me': True,
        'email_id': f'<{subject}@snu.ac.kr>',
        'gmail_thread_id': 'abc123',
    }


class FakeClaude:
    """beta.messages.parse 대역. error가 있으면 raise하고, 없으면 is_ignorable로 답한다."""

    def __init__(self, is_ignorable=True, error=None, stop_reason='end_turn'):
        self.is_ignorable = is_ignorable
        self.error = error
        self.stop_reason = stop_reason
        self.calls = []
        self.beta = NS(messages=NS(parse=self.parse))

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        decision = kwargs['output_format'](is_ignorable=self.is_ignorable, reason='테스트')
        return NS(stop_reason=self.stop_reason, parsed_output=decision)


class TriageTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = f'{tmp.name}/'
        patcher = mock.patch.object(main, 'get_current_path', return_value=self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)
        main.init_db()
        self.classify_result = '행정'
        patcher = mock.patch.object(main, 'classify_email', side_effect=lambda *a, **k: (self.classify_result, {}))
        patcher.start()
        self.addCleanup(patcher.stop)

    def triage(self, emails, claude):
        with mock.patch.object(main, '_get_anthropic_client', return_value=claude):
            return main.triage_emails(emails)

    def trashed_count(self):
        trash_can = f'{self.folder}trash_can'
        return len(os.listdir(trash_can)) if os.path.exists(trash_can) else 0


class MarkedSubjectTest(TriageTestCase):
    def test_ignorable_marked_mail_goes_to_trash_and_is_checked(self):
        email_ = make_email('[재안내]안전환경교육 만족도 조사(커피 기프티콘 제공)')

        kept = self.triage([email_], FakeClaude(is_ignorable=True))

        self.assertEqual(kept, [])
        self.assertEqual(self.trashed_count(), 1)
        self.assertTrue(main.is_checked(email_['hash']))

    def test_mail_claude_wants_to_keep_stays_important(self):
        email_ = make_email('!리마인드! [물리행정실] 복무협약서 제출안내 (~10. 2.까지)')

        kept = self.triage([email_], FakeClaude(is_ignorable=False))

        self.assertEqual([each['subject'] for each in kept], [email_['subject']])
        self.assertEqual(kept[0]['category'], '행정')
        self.assertEqual(self.trashed_count(), 0)

    def test_marker_match_ignores_case(self):
        claude = FakeClaude(is_ignorable=True)

        kept = self.triage([make_email('[REMINDER] K-GMT Science Program Survey')], claude)

        self.assertEqual(kept, [])
        self.assertEqual(len(claude.calls), 1)

    def test_marked_mail_is_judged_without_any_earlier_notice(self):
        claude = FakeClaude(is_ignorable=True)

        self.triage([make_email('[재공지]처음 받는 안내', body=OTHER_BODY)], claude)

        self.assertEqual(len(claude.calls), 1)

    def test_marked_mail_with_added_preamble_is_compared_with_the_earlier_notice(self):
        claude = FakeClaude(is_ignorable=True)
        self.triage([make_email('[기타]첫 만족도 조사 안내')], claude)
        preamble = '아직 참여하지 않으신 분들께 다시 안내드립니다. 응답률이 낮아 기간을 안내드리니 바쁘시더라도 꼭 참여를 부탁드립니다.'

        self.triage([make_email('[재안내]만족도 조사', body=f'{preamble} {NOTICE_BODY}')], claude)

        self.assertIn('[기타]첫 만족도 조사 안내', claude.calls[0]['messages'][0]['content'])

    def test_unmarked_mail_with_added_preamble_is_not_a_repeat(self):
        claude = FakeClaude(is_ignorable=True)
        self.triage([make_email('[기타]첫 만족도 조사 안내')], claude)
        preamble = '아직 참여하지 않으신 분들께 다시 안내드립니다. 응답률이 낮아 기간을 안내드리니 바쁘시더라도 꼭 참여를 부탁드립니다.'

        self.triage([make_email('[기타]만족도 조사', body=f'{preamble} {NOTICE_BODY}')], claude)

        self.assertEqual(claude.calls, [])

    def test_prompt_tells_claude_who_received_the_mail_and_when(self):
        claude = FakeClaude(is_ignorable=True)

        self.triage([make_email('[재공지]처음 받는 안내')], claude)

        prompt = claude.calls[0]['messages'][0]['content']
        self.assertIn('me@snu.ac.kr', prompt)
        self.assertIn('Nov 02, 2026, at 10:00 AM', prompt)


class UnmarkedRepeatTest(TriageTestCase):
    def test_first_mail_is_kept_without_calling_claude(self):
        claude = FakeClaude(is_ignorable=True)

        kept = self.triage([make_email('[중앙도서관]전자책 이용 설문조사')], claude)

        self.assertEqual(len(kept), 1)
        self.assertEqual(claude.calls, [])

    def test_repeat_in_later_run_is_judged_against_the_earlier_mail(self):
        claude = FakeClaude(is_ignorable=True)
        self.triage([make_email('[중앙도서관]전자책 이용 설문조사 안내', date='2026-10-20')], claude)

        kept = self.triage([make_email('[중앙도서관]전자책 이용 설문조사(기프티콘 증정)')], claude)

        self.assertEqual(kept, [])
        self.assertEqual(len(claude.calls), 1)
        prompt = claude.calls[0]['messages'][0]['content']
        self.assertIn('[중앙도서관]전자책 이용 설문조사 안내', prompt)
        self.assertIn('[중앙도서관]전자책 이용 설문조사(기프티콘 증정)', prompt)

    def test_repeat_in_same_run_is_judged_against_the_earlier_mail(self):
        claude = FakeClaude(is_ignorable=True)

        kept = self.triage([make_email('첫 안내'), make_email('다른 제목의 같은 안내')], claude)

        self.assertEqual([each['subject'] for each in kept], ['첫 안내'])
        self.assertEqual(len(claude.calls), 1)

    def test_nearly_identical_body_counts_as_repeat(self):
        claude = FakeClaude(is_ignorable=True)
        self.triage([make_email('첫 안내')], claude)

        self.triage([make_email('둘째 안내', body=NOTICE_BODY + ' 감사합니다.')], claude)

        self.assertEqual(len(claude.calls), 1)

    def test_different_body_is_not_judged(self):
        claude = FakeClaude(is_ignorable=True)
        self.triage([make_email('[기타]같은 제목')], claude)

        kept = self.triage([make_email('[기타]같은 제목', body=OTHER_BODY)], claude)

        self.assertEqual(len(kept), 1)
        self.assertEqual(claude.calls, [])

    def test_empty_bodies_are_not_repeats_of_each_other(self):
        claude = FakeClaude(is_ignorable=True)
        self.triage([make_email('첫 메일', body='')], claude)

        kept = self.triage([make_email('둘째 메일', body='  \n ')], claude)

        self.assertEqual(len(kept), 1)
        self.assertEqual(claude.calls, [])

    def test_retry_of_unfinished_mail_is_not_a_repeat_of_itself(self):
        # finalize_email이 실패한 메일은 checked에 안 들어가 다음 실행에서 똑같은 해시로 다시 온다
        claude = FakeClaude(is_ignorable=True)
        self.triage([make_email('[기타]처리 실패한 메일')], claude)

        kept = self.triage([make_email('[기타]처리 실패한 메일')], claude)

        self.assertEqual(len(kept), 1)
        self.assertEqual(claude.calls, [])

    def test_repeat_of_trash_mail_is_detected(self):
        claude = FakeClaude(is_ignorable=True)
        self.classify_result = 'TRASH'
        with mock.patch.object(main, 'is_lab_mail', return_value=False), \
                mock.patch.object(main, 'am_mentioned', return_value=False):
            self.triage([make_email('[기타]분류기가 버린 첫 안내')], claude)
        self.assertEqual(claude.calls, [])
        self.classify_result = '행정'

        self.triage([make_email('[기타]분류기가 살린 둘째 안내')], claude)

        self.assertEqual(len(claude.calls), 1)

    def test_retried_original_is_not_trashed_because_of_a_later_resend(self):
        # A는 살고 B는 버려진 뒤 A의 finalize_email이 실패하면 A만 다음 실행에 다시 온다
        claude = FakeClaude(is_ignorable=True)
        original = make_email('첫 안내')
        self.triage([original, make_email('같은 내용의 재전송')], claude)
        self.assertEqual(len(claude.calls), 1)

        kept = self.triage([make_email('첫 안내')], claude)

        self.assertEqual([each['subject'] for each in kept], ['첫 안내'])
        self.assertEqual(len(claude.calls), 1)
        self.assertFalse(main.is_checked(original['hash']))

    def test_short_bodies_are_not_repeats_of_each_other(self):
        claude = FakeClaude(is_ignorable=True)
        self.triage([make_email('첫 메일', body='첨부 확인 부탁드립니다')], claude)

        self.triage([make_email('다른 메일', body='첨부 확인 부탁드립니다')], claude)

        self.assertEqual(claude.calls, [])

    def test_image_only_bodies_with_different_images_are_not_repeats(self):
        claude = FakeClaude(is_ignorable=True)
        self.triage([make_email('포스터 1', body='![](https://letter2.snu.ac.kr/upload/massmail/AAA111.jpg)')], claude)

        self.triage([make_email('포스터 2', body='![](https://letter2.snu.ac.kr/upload/massmail/BBB222.jpg)')], claude)

        self.assertEqual(claude.calls, [])

    def test_link_differences_do_not_hide_a_repeat(self):
        claude = FakeClaude(is_ignorable=True)
        self.triage([make_email('첫 안내', body=f'{NOTICE_BODY} [링크](https://letter2.snu.ac.kr/a/b/c/d/e/f/g/h/i/j?id=1)')], claude)

        self.triage([make_email('둘째 안내', body=f'{NOTICE_BODY} [링크](https://other.example.com/p/q/r/s/t/u/v/w/x/y?id=2)')], claude)

        self.assertEqual(len(claude.calls), 1)

    def test_history_older_than_retention_is_deleted_and_not_matched(self):
        claude = FakeClaude(is_ignorable=True)
        self.triage([make_email('[기타]오래된 안내')], claude)
        old = (datetime.datetime.now() - datetime.timedelta(days=91)).isoformat()
        with sqlite3.connect(main.get_db_path()) as conn:
            conn.execute('UPDATE email_history SET created_at = ?', (old,))

        kept = self.triage([make_email('[기타]새 안내')], claude)

        self.assertEqual(len(kept), 1)
        self.assertEqual(claude.calls, [])
        with sqlite3.connect(main.get_db_path()) as conn:
            subjects = [row[0] for row in conn.execute('SELECT subject FROM email_history')]
        self.assertEqual(subjects, ['[기타]새 안내'])


class ExemptionTest(TriageTestCase):
    def test_reply_is_never_judged(self):
        claude = FakeClaude(is_ignorable=True)

        kept = self.triage([make_email('Re: Reminder: arXiv Session')], claude)

        self.assertEqual(len(kept), 1)
        self.assertEqual(claude.calls, [])

    def test_mail_already_in_trash_is_not_judged(self):
        claude = FakeClaude(is_ignorable=False)
        self.classify_result = 'TRASH'
        with mock.patch.object(main, 'is_lab_mail', return_value=False), \
                mock.patch.object(main, 'am_mentioned', return_value=False):
            kept = self.triage([make_email('[재안내]원래 TRASH인 메일')], claude)

        self.assertEqual(kept, [])
        self.assertEqual(claude.calls, [])


class ClaudeFailureTest(TriageTestCase):
    def assert_kept(self, claude):
        email_ = make_email('[재안내]판단이 실패한 메일')

        kept = self.triage([email_], claude)

        self.assertEqual(len(claude.calls), 1)
        self.assertEqual(len(kept), 1)
        self.assertEqual(self.trashed_count(), 0)

    def test_network_error_keeps_mail(self):
        error = anthropic.APIConnectionError(request=httpx.Request('POST', 'https://api.anthropic.com'))
        self.assert_kept(FakeClaude(error=error))

    def test_refusal_keeps_mail(self):
        self.assert_kept(FakeClaude(is_ignorable=True, stop_reason='refusal'))


if __name__ == '__main__':
    unittest.main()
