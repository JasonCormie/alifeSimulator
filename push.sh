#!/bin/bash
echo "**************"
echo "* Remove old *"
echo "**************"
ssh jason@192.168.1.198 'rm -r /home/jason/projects/alife'
echo "************"
echo "* Copy new *"
echo "************"
scp -r /home/jason/projects/alife jason@192.168.1.198:/home/jason/projects/
echo "*********"
echo "* Reset *"
echo "*********"
#ssh jason@192.168.1.198 'cd /home/jason/projects/alife; ./reset_sim.sh'

