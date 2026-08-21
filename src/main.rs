use std::error::Error;
use std::sync::{Arc, Mutex};

use biquad::{Biquad, Coefficients, DirectForm2Transposed, ToHertz, Q_BUTTERWORTH_F32};
use buttplug::{
    device::{ClientDeviceCommandValue, ClientDeviceFeature, ClientDeviceOutputCommand},
    ButtplugClient, ButtplugWebsocketClientTransport,
    serializer::ButtplugClientJSONSerializer,
};
use buttplug_core::{
    connector::ButtplugRemoteConnector,
    message::{ButtplugClientMessageV4, ButtplugServerMessageV4, OutputType},
};
use clap::Parser;
use jack::{
    AudioIn, Client, ClientOptions, ClosureProcessHandler, Control, NotificationHandler, PortFlags,
};
use tokio::sync::{mpsc, Notify};
use tokio::task::spawn_blocking;
use tokio::time::{sleep, timeout, Duration};

struct Notifications;

impl NotificationHandler for Notifications {}

enum Message {
    Data { data: Vec<f32>, sample_rate: usize },
}

type VibrateValues = [f64; 2];
type FilterBank = [DirectForm2Transposed<f32>; 2];

async fn set_vibration_values(
    features: &[ClientDeviceFeature],
    values: VibrateValues,
) -> Result<(), String> {
    let Some((first, second)) = features.get(0).zip(features.get(1)) else {
        return Err("Expected two vibration outputs".to_owned());
    };
    let first_command = async {
        first
            .run_output(&ClientDeviceOutputCommand::Vibrate(
                ClientDeviceCommandValue::Percent(values[0]),
            ))
            .await
            .map_err(|e| format!("motor 1: {e}"))
    };
    let second_command = async {
        sleep(Duration::from_millis(5)).await;
        second
            .run_output(&ClientDeviceOutputCommand::Vibrate(
                ClientDeviceCommandValue::Percent(values[1]),
            ))
            .await
            .map_err(|e| format!("motor 2: {e}"))
    };
    let (first_result, second_result) = tokio::join!(first_command, second_command);
    match (first_result, second_result) {
        (Ok(()), Ok(())) => Ok(()),
        (first, second) => Err(format!("{}{}", first.err().unwrap_or_default(), second.err().map_or(String::new(), |e| format!("; {e}")))),
    }
}

fn create_filters(sample_rate: usize, low: f32, high: f32) -> FilterBank {
    [
        Coefficients::<f32>::from_params(
            biquad::Type::LowPass,
            (sample_rate as u32).hz(),
            low.hz(),
            Q_BUTTERWORTH_F32,
        )
        .unwrap(),
        Coefficients::<f32>::from_params(
            biquad::Type::HighPass,
            (sample_rate as u32).hz(),
            high.hz(),
            Q_BUTTERWORTH_F32,
        )
        .unwrap(),
    ]
    .map(DirectForm2Transposed::<f32>::new)
}

fn analyze_audio(
    data: Vec<f32>,
    mut filters: FilterBank,
    amp: f64,
    noise_gate: f64,
    mut max_value: f64,
    mut total_max_value: [f64; 2],
) -> (VibrateValues, FilterBank, f64, [f64; 2]) {
    let mut values = [0.0, 0.0];

    for (i, filter) in filters.iter_mut().enumerate() {
        let mut sum_squares = 0.0;
        for &d in &data {
            let y = filter.run(d) as f64;
            sum_squares += y * y;
        }
        let rms = if data.is_empty() {
            0.0
        } else {
            (sum_squares / data.len() as f64).sqrt()
        };
        if rms < noise_gate {
            values[i] = 0.0;
            continue;
        }
        if rms > total_max_value[i] {
            total_max_value[i] = rms;
        }
        let x = if total_max_value[i] > 0.0 {
            rms / total_max_value[i]
        } else {
            0.0
        };
        if x > max_value {
            max_value = x;
        }
        values[i] = x;
    }

    for x in values.iter_mut() {
        *x /= max_value;
        *x *= amp;
        if *x > 1.0 {
            *x = 1.0;
        }
        if *x < 0.0 {
            *x = 0.0;
        }
    }
    total_max_value.iter_mut().for_each(|v| *v *= 0.9999);
    max_value *= 0.999;

    (values, filters, max_value, total_max_value)
}

fn float_to_bar(x: f64, n: usize) -> String {
    let mut res = String::new();
    let nf = n as f64;
    for i in 0..n {
        if x >= (i as f64) / (nf - 1.) {
            res += "█";
        } else {
            res += "░";
        }
    }
    res
}

#[derive(Parser)]
struct Opts {
    #[arg(long, short, help = "show debug output")]
    debug: bool,
    #[arg(
        long,
        short,
        help = "frequency in Hz for lowp ass",
        default_value = "650"
    )]
    low: f32,
    #[arg(
        long,
        short = 'f',
        help = "frequency in Hz for high pass",
        default_value = "1200.0"
    )]
    high: f32,
    #[arg(
        long,
        short,
        help = "linear amplification for vibration",
        default_value = "1.1"
    )]
    amp: f64,
    #[arg(
        long,
        help = "milliseconds between vibration updates",
        default_value = "130"
    )]
    update_ms: u64,
    #[arg(
        long,
        help = "filtered RMS level below which vibration is silenced",
        default_value = "0.005"
    )]
    noise_gate: f64,
    #[arg(
        long,
        short,
        help = "URI to Intiface",
        default_value = "ws://localhost:12345/ws"
    )]
    uri: String,
    #[arg(
        help = "connect to all Jack ports with this in their name",
        default_value = "output"
    )]
    filter: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args = Opts::parse();

    let bp = ButtplugClient::new("MusicBoom");
    let transport = ButtplugWebsocketClientTransport::new_insecure_connector(&args.uri);
    let connector = ButtplugRemoteConnector::<
        _,
        ButtplugClientJSONSerializer,
        ButtplugClientMessageV4,
        ButtplugServerMessageV4,
    >::new(transport);
    bp.connect(connector).await?;
    bp.start_scanning().await?;
    bp.stop_scanning().await?;
    let bp_device = bp
        .devices()
        .values()
        .next()
        .cloned()
        .ok_or("No Buttplug devices found")?;

    let (client, _client_status) = Client::new("MusicBoom", ClientOptions::NO_START_SERVER)?;

    let port = client.register_port("MusicBoom", AudioIn::default())?;

    let target_ports = client.ports(
        Some(&format!(".*{}.*", args.filter)),
        None,
        PortFlags::IS_OUTPUT,
    );
    if target_ports.is_empty() {
        println!("No ports found, available:");
        for port in client.ports(None, None, PortFlags::IS_OUTPUT) {
            println!(" - {port}");
        }
        return Ok(());
    }
    for target_port_name in target_ports {
        let target_port = client.port_by_name(&target_port_name).unwrap();
        match client.connect_ports(&target_port, &port) {
            Ok(_) => println!("Connected to port {target_port_name}"),
            Err(_) => println!("Failed to connect to port {target_port_name}"),
        }
    }

    let (tx, mut rx) = mpsc::channel::<Message>(8);
    let latest_vibration = Arc::new(Mutex::new(None::<VibrateValues>));
    let vibration_notify = Arc::new(Notify::new());
    let vibration_shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let vibration_features = bp_device.outputs(OutputType::Vibrate);
    if vibration_features.len() < 2 {
        return Err("The selected device does not expose two vibration outputs".into());
    }

    let latest_vibration_worker = latest_vibration.clone();
    let vibration_notify_worker = vibration_notify.clone();
    let vibration_shutdown_worker = vibration_shutdown.clone();
    let vibrate_handle = tokio::task::spawn(async move {
        let mut active = false;
        let mut backoff_ms = args.update_ms;
        loop {
            if active {
                if timeout(Duration::from_millis(250), vibration_notify_worker.notified())
                    .await
                    .is_err()
                {
                    let _ = timeout(
                        Duration::from_millis(250),
                        set_vibration_values(&vibration_features, [0.0, 0.0]),
                    )
                    .await;
                    active = false;
                    backoff_ms = (backoff_ms.saturating_mul(2)).min(2_000);
                    eprintln!("Vibration deadman triggered; backing off for {backoff_ms} ms");
                    sleep(Duration::from_millis(backoff_ms)).await;
                    continue;
                }
            } else {
                vibration_notify_worker.notified().await;
            }
            let values = latest_vibration_worker.lock().unwrap().take();
            let Some(values) = values else {
                if vibration_shutdown_worker.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                continue;
            };
            let send_result = timeout(
                Duration::from_secs(1),
                set_vibration_values(&vibration_features, values),
            )
            .await;
            match send_result {
                Ok(Ok(())) => {
                    backoff_ms = args.update_ms;
                }
                Ok(Err(e)) => {
                    eprintln!("Buttplug vibrate failed: {e}");
                    let _ = timeout(
                        Duration::from_millis(250),
                        set_vibration_values(&vibration_features, [0.0, 0.0]),
                    )
                    .await;
                    active = false;
                    backoff_ms = (backoff_ms.saturating_mul(2)).min(2_000);
                    eprintln!("Vibration command failed; backing off for {backoff_ms} ms: {e}");
                    sleep(Duration::from_millis(backoff_ms)).await;
                    continue;
                }
                Err(_) => {
                    eprintln!("Buttplug vibrate timed out");
                    let _ = timeout(
                        Duration::from_millis(250),
                        set_vibration_values(&vibration_features, [0.0, 0.0]),
                    )
                    .await;
                    active = false;
                    backoff_ms = (backoff_ms.saturating_mul(2)).min(2_000);
                    eprintln!("Vibration command timed out; backing off for {backoff_ms} ms");
                    sleep(Duration::from_millis(backoff_ms)).await;
                    continue;
                }
            }
            active = true;
            sleep(Duration::from_millis(args.update_ms)).await;
        }
        let _ = timeout(
            Duration::from_secs(1),
            set_vibration_values(&vibration_features, [0.0, 0.0]),
        )
        .await;
    });
    let latest_vibration_for_handle = latest_vibration.clone();
    let vibration_notify_for_handle = vibration_notify.clone();
    let handle = tokio::task::spawn(async move {
        let mut max_value = 1e-10;
        let mut total_max_value = [1e-10, 1e-10];
        let mut filters = None;
        while let Some(Message::Data { data, sample_rate }) = rx.recv().await {
            let filter_bank = filters
                .take()
                .unwrap_or_else(|| create_filters(sample_rate, args.low, args.high));
            let (values, new_filters, new_max_value, new_total_max_value) = spawn_blocking(move || {
                analyze_audio(
                    data,
                    filter_bank,
                    args.amp,
                    args.noise_gate,
                    max_value,
                    total_max_value,
                )
            })
            .await
            .expect("blocking task panicked");

            filters = Some(new_filters);
            max_value = new_max_value;
            total_max_value = new_total_max_value;

            if args.debug {
                print!("{max_value:.4?} {total_max_value:.4?}");
                for &x in &values {
                    print!(" {}", float_to_bar(x, 20));
                }
                println!();
            }
            *latest_vibration_for_handle.lock().unwrap() = Some(values);
            vibration_notify_for_handle.notify_one();
        }
    });

    let async_client = {
        let tx = tx.clone();
        client.activate_async(
            Notifications,
            ClosureProcessHandler::new(move |client, scope| {
                let sample_rate = client.sample_rate();
                let data = port.as_slice(scope).to_vec();
                match tx.try_send(Message::Data { data, sample_rate }) {
                    Ok(_) => Control::Continue,
                    Err(mpsc::error::TrySendError::Closed(_)) => {
                        eprintln!("Channel closed");
                        Control::Quit
                    }
                    Err(mpsc::error::TrySendError::Full(_)) => Control::Continue,
                }
            }),
        )?
    };

    std::io::stdin().read_line(&mut String::new())?;

    async_client.deactivate()?;
    drop(tx);
    handle.await?;
    *latest_vibration.lock().unwrap() = Some([0.0, 0.0]);
    vibration_shutdown.store(true, std::sync::atomic::Ordering::Relaxed);
    vibration_notify.notify_one();
    vibrate_handle.await?;

    Ok(())
}
