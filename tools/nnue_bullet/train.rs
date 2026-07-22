//! bullet training program for YourFish's modern NNUE — `(768 -> 256) x2 -> 1`,
//! SCReLU, Chess768, dual perspective. This is a lightly-edited copy of bullet's
//! own `examples/simple.rs`; the ONLY intentional differences from that example
//! are marked `YF:` below (hidden size, data path, save layout, superbatches).
//!
//! IMPORTANT: bullet's API moves. The runbook (COLAB.md) pins a bullet commit
//! and tells you to diff this against that commit's examples/simple.rs. If a
//! method name here does not compile, copy the current example and re-apply the
//! four `YF:` edits — do not fight stale API from memory.

use bullet_lib::{
    game::inputs::Chess768,
    nn::optimiser::AdamW,
    trainer::{
        save::SavedFormat,
        schedule::{lr, wdl, TrainingSchedule, TrainingSteps},
        settings::LocalSettings,
    },
    value::{loader, ValueTrainerBuilder},
};

const HIDDEN: usize = 256; // YF: bullet's simple.rs uses 128; we widen to 256.
const QA: i16 = 255;
const QB: i16 = 64;
const SCALE: f32 = 400.0;

fn main() {
    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .inputs(Chess768)
        .optimiser(AdamW)
        // YF: sigmoid-MSE value loss (matches bullet's simple.rs; newer bullet
        // requires the loss to be set explicitly).
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        // YF: save the quantised net as a flat i16 blob in EXACTLY this order —
        // pack_net.py prepends the YFNNUE2 header and the Rust engine loads it.
        // l0 weight is written feature-major (row per input feature); l1 weight
        // is [stm block | nstm block] to match the concat order below.
        .save_format(&[
            SavedFormat::id("l0w").quantise::<i16>(QA),
            SavedFormat::id("l0b").quantise::<i16>(QA),
            SavedFormat::id("l1w").quantise::<i16>(QB),
            SavedFormat::id("l1b").quantise::<i16>((QA as i32 * QB as i32) as i16),
        ])
        .build(|builder, stm_inputs, ntm_inputs| {
            // (768 -> HIDDEN) shared feature transformer, applied to both
            // perspectives, SCReLU, concatenated, then -> 1.
            let l0 = builder.new_affine("l0", 768, HIDDEN);
            let l1 = builder.new_affine("l1", 2 * HIDDEN, 1);

            let stm_acc = l0.forward(stm_inputs).screlu();
            let ntm_acc = l0.forward(ntm_inputs).screlu();
            let hidden = stm_acc.concat(ntm_acc);
            l1.forward(hidden)
        });

    let schedule = TrainingSchedule {
        net_id: "yf7M".to_string(),
        eval_scale: SCALE,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 6_104,
            start_superbatch: 1,
            end_superbatch: 300, // YF: 7.2M dataset (4.85M SF + 2.35M ydist); ~champion compute.
        },
        wdl_scheduler: wdl::ConstantWDL { value: 0.5 }, // YF: 0.5 = balance eval & game result.
        lr_scheduler: lr::StepLR { start: 0.001, gamma: 0.3, step: 120 },
        save_rate: 10,
    };

    let settings = LocalSettings {
        threads: 4,
        test_set: None,
        output_directory: "checkpoints",
        batch_queue_size: 64,
    };

    // YF: our data, produced by csv_to_bullet_text.py + `bulletformat` convert
    // (see COLAB.md). One or more binary bulletformat files.
    let data_loader = loader::DirectSequentialDataLoader::new(&["data/yf.bin"]);

    trainer.run(&schedule, &settings, &data_loader);

    // After training, write the quantised net (uses .save_format above).
    trainer.save_to_checkpoint("checkpoints/yf768x256-final");
    println!("done — quantised net under checkpoints/yf768x256-final/");
}
