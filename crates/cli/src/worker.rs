//! The inference thread of the terminal UI: loads the model, waits for the prompt, and streams
//! one [`LiveEvent::Frame`] per token, pausing and stepping on the UI's commands.

use std::ops::ControlFlow;
use std::sync::mpsc::{self, Receiver, Sender};

use neurotop_engine::frame::ReduceConfig;
use neurotop_engine::generate::{Engine, GenerateRequest, StopReason};
use neurotop_engine::sampling::SamplingParams;
use neurotop_engine::{DeviceKind, LoadProgress};
use neurotop_tui::live::{LiveCommand, LiveEvent, LoadStatus, WORKER_THREAD};

/// Everything the inference thread needs besides the prompt.
#[derive(Debug, Clone)]
pub struct WorkerSettings {
    /// Hub id or local directory.
    pub model: String,
    /// Device to run on.
    pub device: DeviceKind,
    /// Skip the chat template.
    pub raw: bool,
    /// Sampling parameters.
    pub sampling: SamplingParams,
    /// Most tokens to generate.
    pub max_tokens: u32,
    /// Compute the logit lens for every layer.
    pub logit_lens: bool,
}

/// Starts the inference thread. Commands go in through the returned sender; events come out
/// of the receiver, which disconnects when the thread ends.
///
/// # Errors
/// If the operating system cannot start the thread.
pub fn spawn(
    settings: WorkerSettings,
) -> std::io::Result<(Sender<LiveCommand>, Receiver<LiveEvent>)> {
    let (commands, inbox) = mpsc::channel();
    let (outbox, events) = mpsc::channel();
    std::thread::Builder::new()
        .name(WORKER_THREAD.to_owned())
        .spawn(move || work(&settings, &inbox, &outbox))?;
    Ok((commands, events))
}

/// The thread body. Every send error means the UI is gone, so the thread just ends.
fn work(settings: &WorkerSettings, inbox: &Receiver<LiveCommand>, outbox: &Sender<LiveEvent>) {
    let progress = outbox.clone();
    let loaded = Engine::load_with_progress(&settings.model, settings.device, move |step| {
        let _ = progress.send(LiveEvent::Loading(load_status(&step)));
    });
    let engine = match loaded {
        Ok(engine) => engine,
        Err(error) => {
            let message = format!(
                "could not load model `{}`: {:#}",
                settings.model,
                anyhow::Error::from(error)
            );
            tracing::error!(%message, "model load failed");
            let _ = outbox.send(LiveEvent::Failed { message });
            return;
        }
    };
    tracing::info!(model = engine.model_id(), device = %settings.device, "model loaded");
    if outbox
        .send(LiveEvent::Loaded {
            model: engine.model_id().to_owned(),
            device: settings.device.to_string(),
        })
        .is_err()
    {
        return;
    }

    let mut gate = Gate::default();
    let Some(prompt) = gate.wait_for_prompt(inbox) else {
        return;
    };
    let request = GenerateRequest {
        prompt,
        raw: settings.raw,
        sampling: settings.sampling,
        max_tokens: settings.max_tokens,
        probes: Some(ReduceConfig {
            logit_lens: settings.logit_lens,
            ..ReduceConfig::default()
        }),
    };
    let meta = match engine.prompt_tokens(&request) {
        Ok(tokens) => engine.trace_meta(&request, tokens),
        Err(error) => {
            let _ = outbox.send(LiveEvent::Failed {
                message: format!("{:#}", anyhow::Error::from(error)),
            });
            return;
        }
    };
    if outbox.send(LiveEvent::Started(Box::new(meta))).is_err() {
        return;
    }
    if gate.turn(inbox) == Turn::Stop {
        let _ = outbox.send(LiveEvent::Finished {
            stop: StopReason::Cancelled.to_string(),
        });
        return;
    }

    let mut generated = 0;
    let result = engine.generate(&request, |token| {
        generated += 1;
        let Some(frame) = token.frame else {
            return ControlFlow::Continue(());
        };
        if outbox.send(LiveEvent::Frame(Box::new(frame))).is_err() {
            return ControlFlow::Break(());
        }
        // The last allowed token needs no permission for a next one.
        if generated < settings.max_tokens && gate.turn(inbox) == Turn::Stop {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    });
    let event = match result {
        Ok(summary) => {
            tracing::info!(tokens = summary.tokens, stop = %summary.stop, "generation finished");
            LiveEvent::Finished {
                stop: summary.stop.to_string(),
            }
        }
        Err(error) => {
            let message = format!("generation failed: {:#}", anyhow::Error::from(error));
            tracing::error!(%message);
            LiveEvent::Failed { message }
        }
    };
    let _ = outbox.send(event);
}

fn load_status(step: &LoadProgress) -> LoadStatus {
    match step {
        LoadProgress::Resolving => LoadStatus::Resolving,
        LoadProgress::Downloading { file, done, total } => LoadStatus::Downloading {
            file: (*file).to_owned(),
            done: *done,
            total: *total,
        },
        LoadProgress::LoadingWeights => LoadStatus::LoadingWeights,
    }
}

/// Whether the next token may be generated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Turn {
    Go,
    Stop,
}

/// Run, pause and step state of the generation, driven by the UI's commands.
#[derive(Debug, Default)]
struct Gate {
    paused: bool,
    /// Tokens granted by `Step` while paused.
    credits: u32,
    stopped: bool,
}

impl Gate {
    fn apply(&mut self, command: &LiveCommand) {
        match command {
            // Steps still pending belong to the step mode being left.
            LiveCommand::Run => {
                self.paused = false;
                self.credits = 0;
            }
            LiveCommand::Pause => {
                self.paused = true;
                self.credits = 0;
            }
            LiveCommand::Step => {
                self.paused = true;
                self.credits += 1;
            }
            LiveCommand::Stop => self.stopped = true,
            LiveCommand::Generate { .. } => {}
        }
    }

    /// Blocks until the next token may be generated, or generation must end.
    fn turn(&mut self, inbox: &Receiver<LiveCommand>) -> Turn {
        while let Ok(command) = inbox.try_recv() {
            self.apply(&command);
        }
        loop {
            if self.stopped {
                return Turn::Stop;
            }
            if !self.paused {
                return Turn::Go;
            }
            if self.credits > 0 {
                self.credits -= 1;
                return Turn::Go;
            }
            match inbox.recv() {
                Ok(command) => self.apply(&command),
                Err(_) => self.stopped = true,
            }
        }
    }

    /// Applies commands until the prompt arrives; `None` if the UI stopped or went away.
    fn wait_for_prompt(&mut self, inbox: &Receiver<LiveCommand>) -> Option<String> {
        loop {
            match inbox.recv() {
                Ok(LiveCommand::Generate { prompt }) => return Some(prompt),
                Ok(LiveCommand::Stop) | Err(_) => return None,
                Ok(command) => self.apply(&command),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::RecvTimeoutError;
    use std::time::Duration;

    use neurotop_engine::testing::write_tiny_model;

    use super::*;

    const WAIT: Duration = Duration::from_secs(5);
    const SILENCE: Duration = Duration::from_millis(200);

    fn queued(commands: &[LiveCommand]) -> (Sender<LiveCommand>, Receiver<LiveCommand>) {
        let (tx, rx) = mpsc::channel();
        for command in commands {
            tx.send(command.clone()).unwrap();
        }
        (tx, rx)
    }

    #[test]
    fn gate_runs_pauses_steps_and_stops() {
        let mut gate = Gate::default();
        let (tx, rx) = queued(&[]);
        assert_eq!(gate.turn(&rx), Turn::Go);
        tx.send(LiveCommand::Pause).unwrap();
        tx.send(LiveCommand::Step).unwrap();
        assert_eq!(gate.turn(&rx), Turn::Go);
        tx.send(LiveCommand::Stop).unwrap();
        assert_eq!(gate.turn(&rx), Turn::Stop);

        let mut gate = Gate::default();
        let (tx, rx) = queued(&[LiveCommand::Pause]);
        drop(tx);
        assert_eq!(gate.turn(&rx), Turn::Stop);
    }

    #[test]
    fn gate_counts_one_token_per_step_even_when_queued() {
        let mut gate = Gate::default();
        let (tx, rx) = queued(&[LiveCommand::Pause, LiveCommand::Step, LiveCommand::Step]);
        assert_eq!(gate.turn(&rx), Turn::Go);
        assert_eq!(gate.turn(&rx), Turn::Go);
        tx.send(LiveCommand::Stop).unwrap();
        assert_eq!(gate.turn(&rx), Turn::Stop);
    }

    #[test]
    fn run_and_pause_drop_unspent_steps() {
        let mut gate = Gate::default();
        let (tx, rx) = queued(&[
            LiveCommand::Pause,
            LiveCommand::Step,
            LiveCommand::Step,
            LiveCommand::Step,
        ]);
        assert_eq!(gate.turn(&rx), Turn::Go);
        tx.send(LiveCommand::Run).unwrap();
        assert_eq!(gate.turn(&rx), Turn::Go);
        tx.send(LiveCommand::Pause).unwrap();
        // Paused with no step pending: the turn must wait for the next command, not spend the
        // two steps left over from before Run.
        let late = tx.clone();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            late.send(LiveCommand::Stop).unwrap();
        });
        assert_eq!(gate.turn(&rx), Turn::Stop);
        stopper.join().unwrap();
    }

    fn tiny_worker(
        max_tokens: u32,
    ) -> (tempfile::TempDir, Sender<LiveCommand>, Receiver<LiveEvent>) {
        let dir = tempfile::tempdir().unwrap();
        write_tiny_model(dir.path()).unwrap();
        let (commands, events) = spawn(WorkerSettings {
            model: dir.path().to_string_lossy().into_owned(),
            device: DeviceKind::Cpu,
            raw: true,
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                seed: 1,
            },
            max_tokens,
            logit_lens: true,
        })
        .unwrap();
        (dir, commands, events)
    }

    /// The next event that is not load progress.
    fn next(events: &Receiver<LiveEvent>) -> LiveEvent {
        loop {
            match events.recv_timeout(WAIT).unwrap() {
                LiveEvent::Loading(_) => {}
                event => return event,
            }
        }
    }

    fn assert_silent(events: &Receiver<LiveEvent>) {
        match events.recv_timeout(SILENCE) {
            Err(RecvTimeoutError::Timeout) => {}
            other => panic!("expected silence, got {other:?}"),
        }
    }

    fn generate(prompt: &str) -> LiveCommand {
        LiveCommand::Generate {
            prompt: prompt.to_owned(),
        }
    }

    #[test]
    fn worker_generates_and_finishes() {
        let (_dir, commands, events) = tiny_worker(5);
        assert!(matches!(next(&events), LiveEvent::Loaded { device, .. } if device == "cpu"));
        commands.send(generate("t3 t4")).unwrap();
        let LiveEvent::Started(meta) = next(&events) else {
            panic!("expected Started");
        };
        assert_eq!(meta.prompt_tokens.len(), 2);
        for i in 0..5 {
            let LiveEvent::Frame(frame) = next(&events) else {
                panic!("expected frame {i}");
            };
            assert!(frame.layers.iter().all(|layer| layer.lens.is_some()));
        }
        assert_eq!(
            next(&events),
            LiveEvent::Finished {
                stop: "token limit".to_owned()
            }
        );
    }

    #[test]
    fn worker_in_step_mode_emits_one_frame_per_step() {
        let (_dir, commands, events) = tiny_worker(5);
        commands.send(LiveCommand::Pause).unwrap();
        commands.send(generate("t3 t4")).unwrap();
        assert!(matches!(next(&events), LiveEvent::Loaded { .. }));
        assert!(matches!(next(&events), LiveEvent::Started(_)));
        assert_silent(&events);
        for _ in 0..2 {
            commands.send(LiveCommand::Step).unwrap();
            assert!(matches!(next(&events), LiveEvent::Frame(_)));
            assert_silent(&events);
        }
        commands.send(LiveCommand::Run).unwrap();
        for _ in 0..3 {
            assert!(matches!(next(&events), LiveEvent::Frame(_)));
        }
        assert!(matches!(next(&events), LiveEvent::Finished { .. }));
    }

    #[test]
    fn stop_while_paused_ends_without_more_frames() {
        let (_dir, commands, events) = tiny_worker(5);
        for command in [LiveCommand::Pause, generate("t3"), LiveCommand::Step] {
            commands.send(command).unwrap();
        }
        assert!(matches!(next(&events), LiveEvent::Loaded { .. }));
        assert!(matches!(next(&events), LiveEvent::Started(_)));
        assert!(matches!(next(&events), LiveEvent::Frame(_)));
        assert_silent(&events);
        commands.send(LiveCommand::Stop).unwrap();
        assert_eq!(
            next(&events),
            LiveEvent::Finished {
                stop: "cancelled".to_owned()
            }
        );
    }

    #[test]
    fn worker_reports_failure_before_started() {
        // 2 prompt tokens + 63 would need 65 of the tiny model's 64 positions.
        let (_dir, commands, events) = tiny_worker(63);
        assert!(matches!(next(&events), LiveEvent::Loaded { .. }));
        commands.send(generate("t3 t4")).unwrap();
        let LiveEvent::Failed { message } = next(&events) else {
            panic!("expected Failed before Started");
        };
        assert!(message.contains("65"), "{message}");
        // Nothing follows: the worker is done (its channel closes) and never says Started.
        assert!(
            matches!(
                events.recv_timeout(SILENCE),
                Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected)
            ),
            "an event followed Failed"
        );
    }

    #[test]
    fn worker_reports_load_errors() {
        let dir = tempfile::tempdir().unwrap();
        let (_commands, events) = spawn(WorkerSettings {
            model: dir.path().to_string_lossy().into_owned(),
            device: DeviceKind::Cpu,
            raw: true,
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                seed: 1,
            },
            max_tokens: 3,
            logit_lens: false,
        })
        .unwrap();
        let LiveEvent::Failed { message } = next(&events) else {
            panic!("expected Failed");
        };
        assert!(message.contains("config.json"), "{message}");
        assert!(message.starts_with("could not load model"), "{message}");
    }

    #[test]
    fn dropping_the_commands_ends_the_worker() {
        let (_dir, commands, events) = tiny_worker(5);
        assert!(matches!(next(&events), LiveEvent::Loaded { .. }));
        drop(commands);
        assert_eq!(
            events.recv_timeout(WAIT),
            Err(RecvTimeoutError::Disconnected)
        );
    }
}
