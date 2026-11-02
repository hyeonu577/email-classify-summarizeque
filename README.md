# email-classify-summarizeque

Automated email management system for SNU (Seoul National University) Gmail accounts. Fetches, classifies, summarizes, and takes action on incoming emails.

## Overview

Emails are fetched via IMAP, classified using a logistic regression classifier with OpenAI embeddings, summarized with Claude models (Sonnet 5.5 for summaries, Opus 5.5 for event extraction and reply decisions), and then processed with follow-up actions depending on the category: notifications, calendar events, Gmail reply drafts, and Todoist tasks.

## Email Categories

**Primary classification (`all`)**
| Category | Description |
|----------|-------------|
| 행정 | Administrative |
| 수업 | Coursework |
| 연주회 | Concerts / performances |
| 기프티콘 | Gift cards / coupons |
| 연구실 | Lab-related |
| TA | Teaching assistant duties |
| TRASH | Unimportant emails |

**Lab sub-classification (`lab`)**
| Category | Description |
|----------|-------------|
| 홍보 | Promotional |
| 콜로퀴움 | Colloquium / seminar |
| 중요 | Important |

## Processing Pipeline

1. **Fetch**: Retrieve recent emails from Gmail inbox via IMAP
2. **Deduplication**: Skip already-processed emails using XXH3-128 hashing (SQLite DB)
3. **Rule-based filtering**: Skip or trash emails matching subject/sender/body keywords
4. **ML classification**: Classify via OpenAI text embeddings + logistic regression
5. **Additional checks**: Detect reply threads, lab emails, and user mentions
   - **Resend filter**: Non-trash, non-reply mail whose subject has a resend marker (`resend_markers` in `constants.json`) or whose body nearly matches a mail from the last 90 days (`email_history` table) is judged by Claude Sonnet. Plain resends become TRASH; submission deadlines, same-day events, corrections, new alerts, and personal nudges stay. If the check fails, the mail stays
6. **Summarization**: Apply category-specific summarization strategies (general / reply / lab). Images in the body are downloaded on the Pi and sent to Claude as base64, because the SNU bulk-mail image server blocks Claude's URL fetcher
7. **Follow-up actions**:
   - Forward summary to self via email
   - Send LINE notification for important emails
   - Extract events from concert/lab emails and add to CalDAV calendar
   - Generate Gmail reply drafts when a response is needed
   - Create Todoist tasks with category-based priority
8. **Trash digest**: Batch-summarize trash emails via the Claude Message Batches API (Haiku 5.5), then send as a single digest email

## File Structure

```
snu_mail/
├── main.py                    # Main entry point (classify, summarize, act)
├── trash_mail_summarize.py    # Trash email batch summarization via Claude Message Batches API
├── email_images.py            # Downloads body images and builds Claude base64 image blocks
├── tests/                     # unittest suite (run: python -m unittest discover -s tests -t .)
├── check_db.py                # DB utility for viewing/deleting processing history
├── hash_update.py             # Bulk hash update script
├── constants.json             # Filtering keywords, priority rules, and other config
├── label_encoder.json         # Maps each model's English classes to Korean labels
├── logreg_model_all.json      # Logistic regression model for primary classification
├── logreg_model_lab.json      # Logistic regression model for lab sub-classification
├── reply-style.xml            # Reply style examples for Claude-based reply generation
├── lab-email-address          # Lab-related email address list
├── credentials.json           # Gmail OAuth client credentials
├── token.json                 # Gmail OAuth token
├── checked_items.db           # SQLite DB tracking processed emails, plus 90 days of email bodies for the resend filter
├── trash_can/                 # Temporary storage for trashed email JSON files
├── jsonl_file_folder/         # Legacy JSONL files from the former OpenAI Batch API (no longer written)
├── true_calendar/             # CalDAV calendar module (git submodule)
├── true_email/                # SMTP email sending module (git submodule)
└── true_line/                 # LINE messaging module (git submodule)
```

## Git Submodules

| Module | Repository | Purpose |
|--------|------------|---------|
| true_calendar | hyeonu577/true-calendar | CalDAV calendar event management |
| true_email | hyeonu577/true-email | Email sending via NAS SMTP |
| true_line | hyeonu577/true-line | LINE message notifications |

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY_EMAIL` | OpenAI API key (classification embeddings only) |
| `ANTHROPIC_API_KEY_EMAIL` | Anthropic API key (summaries, event extraction, reply decisions, trash digest) |
| `SNU_GMAIL_EMAIL_ADDRESS` | SNU Gmail address for IMAP |
| `SNU_GMAIL_PASSWORD` | SNU Gmail app password |
| `TODOIST_API_TOKEN` | Todoist API token |
| `USER_NAME` | User name used in generated replies |
| `MY_NAMES` | Comma-separated names for mention detection |
| `MY_NAME_EXCEPTIONS` | Regex exception pattern for mention detection |

## Key Dependencies

- `anthropic==1.15.0` - Claude summaries, event extraction, reply decisions, trash digest batches
- `openai` - Classification embeddings
- `numpy` - Email classification (logistic regression inference)
- `xxhash` - Fast hashing for deduplication
- `html2text` - HTML email body conversion
- `todoist-api-python` - Todoist task management
- `google-api-python-client`, `google-auth` - Gmail API (reply drafts)
- `pydantic` - Structured output parsing
- `python-dotenv` - Environment variable loading
- `requests` - Image downloads
- `pillow` - Image type detection, validation, and resizing for Claude

## Usage

```bash
# Classify and process emails
python main.py

# Check and start trash email batch summarization
python trash_mail_summarize.py

# View processing history
python check_db.py
```
