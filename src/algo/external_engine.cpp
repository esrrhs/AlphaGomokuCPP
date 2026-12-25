#include "algo/external_engine.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <sstream>
#include <stdexcept>

#ifndef _WIN32
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace algo {
namespace {

bool parseCoord(const std::string& line, int& x, int& y) {
    std::string s = line;
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t'))
        s.pop_back();
    const size_t start = s.find_first_not_of(" \t");
    if (start == std::string::npos) return false;
    s = s.substr(start);
    if (s.empty()) return false;
    for (char c : s) {
        if (!(std::isdigit(static_cast<unsigned char>(c)) || c == ',' || c == ' ' || c == '\t'))
            return false;
    }
    std::istringstream is(s);
    char comma = 0;
    if (!(is >> x >> comma >> y) || comma != ',') return false;
    return true;
}

#ifndef _WIN32

class PiskvorkProcess {
public:
    PiskvorkProcess(const std::string& engineDir, const std::string& engineExe, int turnMs)
        : turnMs_(std::max(1, turnMs)) {
        std::signal(SIGPIPE, SIG_IGN);
        const std::filesystem::path exePath = std::filesystem::path(engineDir) / engineExe;
        if (!std::filesystem::exists(exePath)) {
            throw std::runtime_error("external engine not found: " + exePath.string());
        }
        int inPipe[2];
        int outPipe[2];
        if (pipe(inPipe) != 0 || pipe(outPipe) != 0) {
            throw std::runtime_error("failed to create pipes for external engine");
        }
        pid_ = fork();
        if (pid_ < 0) {
            throw std::runtime_error("failed to fork external engine");
        }
        if (pid_ == 0) {
            dup2(inPipe[0], STDIN_FILENO);
            dup2(outPipe[1], STDOUT_FILENO);
            dup2(outPipe[1], STDERR_FILENO);
            close(inPipe[0]);
            close(inPipe[1]);
            close(outPipe[0]);
            close(outPipe[1]);
            if (chdir(engineDir.c_str()) != 0) _exit(126);
            // The trainer runs at low priority (nice 10); give the engine normal
            // priority so its per-move time budget is not starved by training.
            setpriority(PRIO_PROCESS, 0, 0);
            std::string exeArg = "./" + engineExe;
            execl(exeArg.c_str(), exeArg.c_str(), "--config=config.toml", (char*)nullptr);
            _exit(127);
        }
        close(inPipe[0]);
        close(outPipe[1]);
        fdIn_ = inPipe[1];
        fdOut_ = outPipe[0];

        sendLine("INFO RULE 0");
        sendLine("INFO TIMEOUT_TURN " + std::to_string(std::max(1, turnMs)));
        sendLine("INFO TIMEOUT_MATCH 0");
        // A huge TIME_LEFT makes engines allocate near-unbounded per-move time
        // (they divide the remaining match time by the expected move count), so
        // keep it proportional to the per-move budget.
        sendLine("INFO TIME_LEFT " + std::to_string(std::max(10000, turnMs_ * 20)));
    }

    ~PiskvorkProcess() {
        if (pid_ > 0) {
            try {
                sendLine("END");
            } catch (...) {
            }
            if (fdIn_ >= 0) close(fdIn_);
            if (fdOut_ >= 0) close(fdOut_);
            int status = 0;
            bool reaped = false;
            for (int i = 0; i < 20; ++i) {
                const pid_t r = waitpid(pid_, &status, WNOHANG);
                if (r == pid_) {
                    reaped = true;
                    break;
                }
                usleep(50000);
            }
            if (!reaped) {
                kill(pid_, SIGKILL);
                waitpid(pid_, &status, 0);
            }
        }
    }

    PiskvorkProcess(const PiskvorkProcess&) = delete;
    PiskvorkProcess& operator=(const PiskvorkProcess&) = delete;

    void newGame() {
        sendLine("START 15");
        // Model loading can be slow when the trainer saturates the CPU.
        waitForOk(60000);
    }

    int beginGame() {
        sendLine("BEGIN");
        return waitForMove(60000);
    }

    int turn(int opponentCell) {
        const int c = gomoku::colOf(opponentCell);
        const int r = gomoku::rowOf(opponentCell);
        sendLine("TURN " + std::to_string(c) + "," + std::to_string(r));
        // Generous wall-clock margin: the trainer keeps the CPU busy, so the
        // engine's own time budget can stretch a lot in wall-clock terms.
        return waitForMove(turnMs_ + 60000);
    }

    void setTurnMs(int ms) { turnMs_ = ms; }

private:
    void sendLine(const std::string& line) {
        if (fdIn_ < 0) throw std::runtime_error("external engine stdin is closed");
        lastSent_ = line;
        const std::string data = line + "\n";
        size_t off = 0;
        while (off < data.size()) {
            const ssize_t n = write(fdIn_, data.data() + off, data.size() - off);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("failed to write to external engine");
            }
            off += static_cast<size_t>(n);
        }
    }

    bool readLine(std::string& out, int timeoutMs) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        while (true) {
            const size_t nl = buffer_.find('\n');
            if (nl != std::string::npos) {
                out = buffer_.substr(0, nl);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                buffer_.erase(0, nl + 1);
                return true;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return false;
            const auto remain =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            pollfd pfd{};
            pfd.fd = fdOut_;
            pfd.events = POLLIN;
            const int pr = poll(&pfd, 1, static_cast<int>(std::max<int64_t>(1, remain)));
            if (pr < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("poll failed on external engine");
            }
            if (pr == 0) continue;
            char buf[4096];
            const ssize_t n = read(fdOut_, buf, sizeof(buf));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("read failed on external engine");
            }
            if (n == 0) throw std::runtime_error("external engine exited unexpectedly");
            buffer_.append(buf, static_cast<size_t>(n));
        }
    }

    void waitForOk(int timeoutMs) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        std::string seen;
        while (true) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                throw std::runtime_error("timeout waiting for external engine OK (last output: " +
                                         (seen.empty() ? std::string("<none>") : seen) + ")");
            }
            const auto remain =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            std::string line;
            if (!readLine(line, static_cast<int>(std::max<int64_t>(1, remain)))) continue;
            if (line == "OK") return;
            if (line.rfind("ERROR", 0) == 0) {
                throw std::runtime_error("external engine error: " + line);
            }
            if (seen.size() < 300) {
                if (!seen.empty()) seen += " | ";
                seen += line;
            }
        }
    }

    int waitForMove(int timeoutMs) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        std::string seen;
        while (true) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                throw std::runtime_error("timeout waiting for external engine move after [" +
                                         lastSent_ + "] (last output: " +
                                         (seen.empty() ? std::string("<none>") : seen) + ")");
            }
            const auto remain =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            std::string line;
            if (!readLine(line, static_cast<int>(std::max<int64_t>(1, remain)))) continue;
            int x = -1, y = -1;
            if (!parseCoord(line, x, y)) {
                if (line.rfind("ERROR", 0) == 0) {
                    throw std::runtime_error("external engine error: " + line);
                }
                if (seen.size() < 300) {
                    if (!seen.empty()) seen += " | ";
                    seen += line;
                }
                continue;
            }
            if (x < 0 || x >= gomoku::kBoardSize || y < 0 || y >= gomoku::kBoardSize) {
                if (x == -1 && y == -1) return -1;  // pass
                throw std::runtime_error("external engine returned out-of-board move: " + line);
            }
            return gomoku::cellIndex(y, x);
        }
    }

    pid_t pid_ = -1;
    int fdIn_ = -1;
    int fdOut_ = -1;
    std::string lastSent_;
    int turnMs_ = 300;
    std::string buffer_;
};

#else

class PiskvorkProcess {
public:
    PiskvorkProcess(const std::string&, const std::string&, int) {
        throw std::runtime_error("external engine evaluation is not implemented on Windows");
    }
    void newGame() {}
    int beginGame() { return -1; }
    int turn(int) { return -1; }
    void setTurnMs(int) {}
};

#endif

}  // namespace

ArenaResult playAgainstExternalWithPolicy(
    const std::function<int(const gomoku::Board&)>& chooseMove, int games,
    const ExternalMatchConfig& cfg, std::mt19937_64& rng) {
    if (games <= 0) throw std::runtime_error("games must be positive");
    PiskvorkProcess engine(cfg.engineDir, cfg.engineExe, cfg.turnMs);
    if (cfg.turnMs > 0) engine.setTurnMs(cfg.turnMs);

    ArenaResult result;
    result.games = games;
    int totalPlies = 0;

    for (int g = 0; g < games; ++g) {
        engine.newGame();
        gomoku::Board board;
        const bool neuralIsBlack = (g % 2 == 0);
        const gomoku::Cell neuralColor = neuralIsBlack ? gomoku::kBlack : gomoku::kWhite;

        while (!board.isTerminal() && board.moveCount() < cfg.maxPlies) {
            int move = -1;
            if (board.toMove() == neuralColor) {
                move = chooseMove(board);
                if (move >= 0 && !board.isLegal(move)) {
                    throw std::runtime_error("policy produced an illegal move");
                }
            } else {
                move = board.moveCount() == 0 ? engine.beginGame()
                                              : engine.turn(board.lastMove());
            }
            if (move < 0) continue;  // pass (should not happen in freestyle gomoku)
            if (!board.isLegal(move)) {
                throw std::runtime_error("external engine returned an illegal cell: " +
                                         std::to_string(move));
            }
            board.play(move);
        }

        totalPlies += board.moveCount();
        const gomoku::GameResult res =
            board.isTerminal() ? board.result() : gomoku::GameResult::Draw;
        const gomoku::Cell winner = gomoku::winnerCell(res);
        if (winner == gomoku::kEmpty) {
            ++result.draws;
        } else if (winner == neuralColor) {
            ++result.wins;
        } else {
            ++result.losses;
        }
    }

    result.score =
        (static_cast<float>(result.wins) + 0.5f * static_cast<float>(result.draws)) /
        static_cast<float>(games);
    result.avgPlies = static_cast<float>(totalPlies) / static_cast<float>(games);
    return result;
}

ArenaResult playAgainstExternal(Evaluator& neural, int games, const ExternalMatchConfig& cfg,
                                std::mt19937_64& rng) {
    auto moveFn = [&](const gomoku::Board& board) {
        MCTS mcts(cfg.neuralMcts);
        mcts.reset(board, &rng);
        mcts.search(neural);
        int move = mcts.bestMove();
        if (move < 0) move = mcts.sampleMove(0.0f, rng);
        return move;
    };
    return playAgainstExternalWithPolicy(moveFn, games, cfg, rng);
}

}  // namespace algo
