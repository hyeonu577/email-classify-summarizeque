"""카테고리별 알림 전달을 확인한다. 실제 메일은 보내지 않고 true_email만 가짜로 바꾼다.

main.py는 gitignore된 constants.json 등을 읽으므로 이 Pi(운영 폴더나 링크를 건 worktree)에서만 돈다.
"""
import unittest
from unittest import mock

import main

FORWARD = {'연주회': ['friend@example.com']}


def make_email(category):
    return {'category': category, 'subject': '정기 연주회 안내', 'body': '본문', 'to_me': True}


@mock.patch.object(main, '_CATEGORY_FORWARD_ADDRESSES', FORWARD)
@mock.patch.object(main.true_line, 'send_text')
@mock.patch.object(main.true_email, 'send_email')
@mock.patch.object(main.true_email, 'self_email')
class CategoryForwardTest(unittest.TestCase):
    def test_concert_goes_to_me_and_forward_address(self, self_email, send_email, _line):
        main._send_notifications(make_email('연주회'), '[연주회] 정기 연주회 안내', '보낸이', '요약')

        expected_body = '보낸이\n\n요약\n\n\n본문'
        self_email.assert_called_once_with('[연주회] 정기 연주회 안내', expected_body)
        send_email.assert_called_once_with('[연주회] 정기 연주회 안내', expected_body, 'friend@example.com')

    def test_other_category_is_not_forwarded(self, self_email, send_email, _line):
        main._send_notifications(make_email('공지'), '[공지] 안내', '보낸이', '요약')

        self_email.assert_called_once()
        send_email.assert_not_called()

    def test_forward_failure_does_not_raise(self, self_email, send_email, _line):
        send_email.side_effect = OSError('SMTP down')

        with self.assertLogs(level='ERROR'):
            main._send_notifications(make_email('연주회'), '[연주회] 정기 연주회 안내', '보낸이', '요약')

        self_email.assert_called_once()


if __name__ == '__main__':
    unittest.main()
