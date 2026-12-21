//go:build e2e

package e2e

import (
	"context"
	"testing"
	"time"

	"github.com/entireio/external-agents/e2e/entire"
	"github.com/entireio/external-agents/e2e/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestLifecycle_HermesInteractiveExitEndsSession covers the Hermes teardown
// mapping live: on_session_end fires after every turn and maps to TurnEnd, so
// the session stays open across turns; on_session_finalize fires when the
// interactive CLI exits and is the only hook that maps to SessionEnd.
func TestLifecycle_HermesInteractiveExitEndsSession(t *testing.T) {
	testutil.ForEachAgent(t, 3*time.Minute, func(t *testing.T, s *testutil.RepoState, ctx context.Context) {
		if s.Agent.Name() != "hermes" {
			t.Skip("hermes-specific lifecycle test")
		}

		session := s.StartSession(t, ctx)
		require.NotNil(t, session, "hermes must support interactive sessions")

		s.Send(t, session, "Create a file called first-turn.txt containing 'one'. Do not ask for confirmation.")
		s.WaitFor(t, session, s.Agent.PromptPattern(), 60*time.Second)
		testutil.WaitForFileExists(t, s.Dir, "first-turn.txt", 10*time.Second)
		testutil.WaitForSessionIdle(t, s.Dir, 10*time.Second)

		s.Send(t, session, "Create a file called second-turn.txt containing 'two'. Do not ask for confirmation.")
		s.WaitFor(t, session, s.Agent.PromptPattern(), 60*time.Second)
		testutil.WaitForFileExists(t, s.Dir, "second-turn.txt", 10*time.Second)
		testutil.WaitForSessionIdle(t, s.Dir, 10*time.Second)

		open := hermesSessionIn(t, s.Dir)
		assert.NotEqual(t, "ended", open.Status, "a finished turn must not end the Hermes session")
		assert.Equal(t, 2, open.Turns)

		s.Send(t, session, "/exit")
		ended := waitForHermesSessionStatus(t, s.Dir, "ended", 30*time.Second)
		assert.Equal(t, open.SessionID, ended.SessionID)
		assert.Equal(t, 2, ended.Turns)
		assert.ElementsMatch(t, []string{"first-turn.txt", "second-turn.txt"}, ended.FilesTouched)

		s.Git(t, "add", "first-turn.txt", "second-turn.txt")
		s.Git(t, "commit", "-m", "two hermes turns")
		testutil.WaitForCheckpoint(t, s, 30*time.Second)
		cpID := testutil.AssertHasCheckpointTrailer(t, s.Dir, "HEAD")
		testutil.AssertCheckpointHasSingleSession(t, s.Dir, cpID)
		testutil.AssertCheckpointFilesTouched(t, s.Dir, cpID, []string{"first-turn.txt", "second-turn.txt"})
		testutil.ValidateCheckpointDeep(t, s.Dir, testutil.DeepCheckpointValidation{
			CheckpointID:              cpID,
			ExpectedTranscriptContent: []string{"first-turn.txt", "second-turn.txt"},
		})
	})
}

// hermesSessionIn returns the only Hermes session recorded for dir.
func hermesSessionIn(t *testing.T, dir string) entire.Session {
	t.Helper()
	var found []entire.Session
	for _, session := range entire.SessionList(t, dir) {
		if session.Agent == "Hermes Agent" && session.WorktreePath == dir {
			found = append(found, session)
		}
	}
	require.Len(t, found, 1, "expected one Hermes session in %s, got %+v", dir, found)
	return found[0]
}

func waitForHermesSessionStatus(t *testing.T, dir, status string, timeout time.Duration) entire.Session {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for {
		session := hermesSessionIn(t, dir)
		if session.Status == status || time.Now().After(deadline) {
			require.Equal(t, status, session.Status, "Hermes session %s status after %s", session.SessionID, timeout)
			return session
		}
		time.Sleep(500 * time.Millisecond)
	}
}
