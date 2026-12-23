# BlueHive launches

For BlueHive Slurm work, use the [pinned launch pattern](docs/current_pcn_reference.md#bluehive-slurm-launch-pattern)
when writing launch commands, submission scripts, and documentation. Start from
the successful recipe for the requested experiment. Show the module swap in
the Bash login shell and source both the outer launcher and its submission
schedulers. Starting a new Bash interpreter can lose the working partition setup.
