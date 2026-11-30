"""Compose의 해석 결과에서 서비스 키를 출력 없이 검증한다."""

import json
import subprocess
import sys


def main() -> int:
    try:
        service, name, *command = sys.argv[1:]
        if command:
            # Compose 오류 본문에도 잘못 입력한 비밀이 포함될 수 있다.
            result = subprocess.run(command, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL)
            if result.returncode:
                code = (result.returncode if result.returncode > 0
                        else 128 - result.returncode)
                print('Compose configuration failed; startup aborted '
                      f'(exit {code}).', file=sys.stderr)
                return code
            config = json.loads(result.stdout)
        else:
            config = json.load(sys.stdin)
        key = config['services'][service]['environment'][name]
        if (not isinstance(key, str) or not key or
                key != key.strip()):
            raise ValueError
    except OSError:
        print('Unable to read Compose configuration; startup aborted.',
              file=sys.stderr)
        return 1
    except (KeyError, TypeError, ValueError):
        print('Invalid API key configuration; startup aborted.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
